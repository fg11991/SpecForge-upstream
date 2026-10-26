import json
import logging
import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoConfig

from specforge.modeling.target.checkpoint import (
    list_checkpoint_keys,
    load_checkpoint_tensors,
    resolve_checkpoint_dir,
)

logger = logging.getLogger(__name__)


# DeepSeek publishes its V4 checkpoints under the runtime tensor names its own
# inference code uses (``embed`` / ``head`` / ``layers.N`` / ``mtp.N``) rather
# than the HF export names the defaults assume.  Both name the same tensors, so
# resolve one to the other instead of making every caller pass an override.
_TARGET_KEY_ALIASES = {
    "model.embed_tokens.weight": ("embed.weight",),
    "lm_head.weight": ("head.weight",),
}


def _resolve_target_key(configured: str, available) -> Optional[str]:
    """Return the checkpoint's name for `configured`, or None if absent."""

    if configured in available:
        return configured
    for alias in _TARGET_KEY_ALIASES.get(configured, ()):
        if alias in available:
            logger.info(
                "Target checkpoint has no %r; using %r instead.", configured, alias
            )
            return alias
    return None


class MissingTargetWeightError(ValueError, RuntimeError):
    """A required target embedding/head tensor is not in the checkpoint."""


def _download_required_shards(model_path: str, cache_dir, keys) -> str:
    """Fetch only the shards that hold ``keys`` from a Hub repository.

    A target checkpoint is hundreds of GiB, of which the embedding and LM head
    are one or two shards. Local rank 0 resolves the keys against the index and
    downloads those shards; the other ranks wait on one collective and then
    read the same files from the cache instead of racing their own downloads.
    """

    index_name = "model.safetensors.index.json"
    local_rank = int(
        os.environ.get(
            "LOCAL_RANK", str(dist.get_rank() if dist.is_initialized() else 0)
        )
    )
    downloader = local_rank == 0

    def fetch(local_files_only: bool) -> str:
        index_path = hf_hub_download(
            repo_id=model_path,
            filename=index_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        with open(index_path, encoding="utf-8") as stream:
            weight_map = json.load(stream).get("weight_map", {})
        resolved = [_resolve_target_key(key, weight_map) for key in keys]
        missing = [key for key, found in zip(keys, resolved) if found is None]
        if missing:
            raise ValueError(f"target checkpoint index is missing {missing}")
        files = sorted({weight_map[key] for key in resolved})
        return snapshot_download(
            repo_id=model_path,
            cache_dir=cache_dir,
            allow_patterns=["*.json", index_name, *files],
            local_files_only=local_files_only,
        )

    local_path, error = None, None
    if downloader:
        try:
            local_path = fetch(local_files_only=False)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if dist.is_available() and dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        failures = [item for item in errors if item]
        if failures:
            raise RuntimeError(
                "target embedding/head download failed: " + "; ".join(failures)
            )
    elif error:
        raise RuntimeError("target embedding/head download failed: " + error)
    if not downloader:
        local_path = fetch(local_files_only=True)
    return local_path


class _RawConfigShim:
    """Attribute view for released checkpoints with an unregistered model type."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(name) from None
        return _RawConfigShim(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict:
        return dict(self._data)


def load_target_config(
    model_path: str,
    *,
    cache_dir: Optional[str] = None,
    trust_remote_code: bool = False,
):
    """Load a target config, falling back to its public raw ``config.json``."""

    try:
        return AutoConfig.from_pretrained(
            model_path,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
    except (ValueError, KeyError, OSError) as auto_error:
        if os.path.isdir(model_path):
            config_path = os.path.join(model_path, "config.json")
        elif os.path.isfile(model_path):
            config_path = model_path
        else:
            try:
                config_path = hf_hub_download(
                    repo_id=model_path,
                    filename="config.json",
                    cache_dir=cache_dir,
                )
            except Exception:
                raise auto_error
        try:
            with open(config_path, encoding="utf-8") as config_file:
                return _RawConfigShim(json.load(config_file))
        except (OSError, ValueError):
            raise auto_error


def target_text_config(config):
    return getattr(config, "text_config", config)


def target_ties_word_embeddings(config) -> bool:
    return any(
        getattr(candidate, "tie_word_embeddings", False)
        for candidate in (config, target_text_config(config))
    )


def target_vocab_size(config) -> int:
    text_config = target_text_config(config)
    return int(
        getattr(text_config, "padded_vocab_size", None) or text_config.vocab_size
    )


def target_hidden_size(config) -> int:
    text_config = target_text_config(config)
    return int(text_config.hidden_size)


class TargetEmbeddingsAndHead(nn.Module):
    """
    Efficiently loads only the embedding layer and lm_head from a pretrained model.
    Handles safetensors slicing and Weight Tying correctly.
    """

    def __init__(self, config, head_only: bool = False):
        super().__init__()
        self.config = config
        text_config = target_text_config(config)
        vocab_size = target_vocab_size(text_config)
        hidden_size = int(text_config.hidden_size)
        self.head_only = bool(head_only)
        # A drafter that carries its own input embedding never reads this one,
        # and on DeepSeek-V4 it is 129280 x 4096 -- 0.986 GiB of bf16 sitting on
        # every rank. head_only skips creating it, so it is never allocated
        # rather than allocated and later dropped.
        self.embed_tokens = (
            None
            if self.head_only
            else nn.Embedding(
                vocab_size,
                hidden_size,
                padding_idx=getattr(text_config, "pad_token_id", None),
            )
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        embed_key: Optional[str] = None,
        lm_head_key: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = False,
        head_only: bool = False,
    ) -> "TargetEmbeddingsAndHead":

        # 1. Load Config
        config = load_target_config(
            model_path,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
        )
        # Tied weights are one tensor serving both roles, so there is nothing
        # to skip; fall back to the full load rather than special-casing it.
        if head_only and target_ties_word_embeddings(config):
            logger.info(
                "target embedding and LM head are tied; loading both despite "
                "head_only, since they are the same tensor"
            )
            head_only = False
        instance = cls(config, head_only=head_only).to(dtype=dtype)

        if embed_key is None:
            embed_key = "model.embed_tokens.weight"
        if lm_head_key is None:
            lm_head_key = "lm_head.weight"

        # 2. Handle Weight Tying
        tie_weights = target_ties_word_embeddings(config)

        if not os.path.exists(model_path):
            if instance.embed_tokens is None:
                needed = [lm_head_key]
            elif tie_weights:
                needed = [embed_key]
            else:
                needed = [embed_key, lm_head_key]
            model_path = _download_required_shards(model_path, cache_dir, needed)

        # 3. Load Weights
        instance._load_weights(
            model_path,
            embed_key,
            lm_head_key,
            tie_weights,
            cache_dir=cache_dir,
        )

        text_config = target_text_config(config)
        mup_multiplier = getattr(
            text_config,
            "logits_mup_width_multiplier",
            getattr(config, "logits_mup_width_multiplier", None),
        )
        if mup_multiplier:
            # head_only leaves no embedding to be tied to; the head is its own
            # tensor and is folded exactly once below.
            tied = (
                instance.embed_tokens is not None
                and instance.lm_head.weight is instance.embed_tokens.weight
            )
            if tied:
                raise RuntimeError(
                    "cannot fold logits_mup_width_multiplier into a tied "
                    "embedding/LM head"
                )
            instance.lm_head.weight.data.div_(float(mup_multiplier))
            instance.lm_head_mup_folded = float(mup_multiplier)

        # 4. Move to Device & Freeze
        instance.to(device=device, dtype=dtype)
        instance.eval()
        instance.requires_grad_(False)

        return instance

    @torch.no_grad()
    def _load_weights(
        self,
        model_path: str,
        embed_key: str,
        lm_head_key: str,
        tie_weights: bool,
        cache_dir: Optional[str] = None,
    ) -> set[str]:
        available = set(
            list_checkpoint_keys(resolve_checkpoint_dir(model_path, cache_dir=cache_dir))
        )
        embed_key = _resolve_target_key(embed_key, available) or embed_key
        lm_head_key = _resolve_target_key(lm_head_key, available) or lm_head_key
        head_only = self.embed_tokens is None
        keys = {lm_head_key} if head_only else {embed_key, lm_head_key}
        if not tie_weights:
            missing = sorted(keys - available)
            if missing:
                similar = sorted(
                    name
                    for name in available
                    if name.endswith(("embed_tokens.weight", "embed.weight"))
                    or name.endswith(("lm_head.weight", "head.weight"))
                )
                raise MissingTargetWeightError(
                    "Required target weight keys are missing from the checkpoint: "
                    f"{missing}. Embedding/head-like keys the checkpoint does "
                    f"have: {similar or 'none'}. Set model.embedding_key / "
                    "model.lm_head_key to the right names."
                )
        try:
            if tie_weights:
                tensors = load_checkpoint_tensors(
                    model_path, key_filter=keys.__contains__, cache_dir=cache_dir
                )
                if not tensors:
                    raise KeyError(
                        f"Checkpoint is missing tied tensors: {sorted(keys)}"
                    )
            else:
                tensors = load_checkpoint_tensors(
                    model_path, keys=keys, cache_dir=cache_dir
                )
        except KeyError as exc:
            raise RuntimeError(
                f"Required target weight tensors were not loaded: {exc}"
            ) from exc

        reference = self.lm_head.weight
        for key, tensor in tensors.items():
            if tensor.shape != reference.shape:
                raise RuntimeError(
                    f"Shape mismatch for {key}. Expected {reference.shape}, "
                    f"got {tensor.shape}"
                )
            tensors[key] = tensor.to(dtype=reference.dtype)

        if head_only:
            self.lm_head.weight.copy_(tensors[lm_head_key])
            return set(tensors)

        if tie_weights and len(tensors) > 1:
            tie_weights = torch.equal(tensors[embed_key], tensors[lm_head_key])
            if not tie_weights:
                logger.warning(
                    "The config requests tying %s and %s, but the checkpoint contains "
                    "different values. Keeping the weights separate.",
                    embed_key,
                    lm_head_key,
                )
        embedding = tensors[embed_key] if embed_key in tensors else tensors[lm_head_key]
        lm_head = tensors[lm_head_key] if lm_head_key in tensors else embedding
        if not tie_weights and self.lm_head.weight is self.embed_tokens.weight:
            self.lm_head.weight = nn.Parameter(
                self.lm_head.weight.clone(),
                requires_grad=self.lm_head.weight.requires_grad,
            )
        self.embed_tokens.weight.copy_(embedding)
        if tie_weights:
            self.lm_head.weight = self.embed_tokens.weight
        else:
            self.lm_head.weight.copy_(lm_head)

        return set(tensors)


__all__ = [
    "TargetEmbeddingsAndHead",
    "load_target_config",
    "target_text_config",
    "target_ties_word_embeddings",
    "target_vocab_size",
]
