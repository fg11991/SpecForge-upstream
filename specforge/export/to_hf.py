# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Export a DataFlow training checkpoint to an HF-format draft directory.

The output loads back through ``AutoDraftModel.from_pretrained`` (e.g. to
finetune from it). EAGLE-family embeddings may be absent by design — training
reloads frozen embeddings from the target — while DFlash-family drafts do not
own an embedding at all.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import shutil
import tempfile
from typing import Dict, List, Optional

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from specforge.export.checkpoint_io import (
    apply_legacy_rope_scaling,
    materialize_draft,
    resolve_training_state,
)


def _load_embedding_tensor(source: str, key: str) -> torch.Tensor:
    """Read one target embedding without materializing the target lm_head."""
    root = source if os.path.exists(source) else snapshot_download(repo_id=source)
    index_paths = glob.glob(os.path.join(root, "*.index.json"))
    if len(index_paths) > 1:
        raise FileNotFoundError(f"multiple index files found under {root}")
    if index_paths:
        with open(index_paths[0], encoding="utf-8") as handle:
            weight_file = json.load(handle).get("weight_map", {}).get(key)
        if not weight_file:
            raise KeyError(f"embedding key {key!r} is absent from {index_paths[0]}")
        path = os.path.join(root, weight_file)
    else:
        candidates = glob.glob(os.path.join(root, "*.safetensors"))
        candidates += glob.glob(os.path.join(root, "*.bin"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"expected one model weight file under {root}, found {len(candidates)}"
            )
        path = candidates[0]

    if path.endswith(".safetensors"):
        with safe_open(path, framework="pt") as handle:
            if key not in handle.keys():
                raise KeyError(f"embedding key {key!r} is absent from {path}")
            return handle.get_tensor(key)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if key not in state:
        raise KeyError(f"embedding key {key!r} is absent from {path}")
    return state[key]


def export_to_hf(
    checkpoint_path: str,
    draft_config_path: str,
    output_dir: str,
    *,
    vocab_mapping_path: Optional[str] = None,
    embedding_source: Optional[str] = None,
    embedding_key: str = "model.embed_tokens.weight",
) -> str:
    """Write the checkpoint's draft as an HF directory; returns ``output_dir``.

    The exported directory is SELF-CONTAINED (reloads via ``from_pretrained``
    with no missing keys). Draft checkpoints deliberately exclude the frozen
    embedding, so it must come from somewhere real: pass ``embedding_source``
    (the target model path/dir — the embedding is deterministic from it) unless
    the checkpoint itself carries ``embed_tokens.weight``. A randomly
    initialized embedding would silently break serving, so its absence raises.
    """
    state = resolve_training_state(checkpoint_path)
    model = materialize_draft(
        state, draft_config_path, vocab_mapping_path=vocab_mapping_path
    )
    full_state = dict(model.state_dict())
    owns_embedding = hasattr(model, "embed_tokens")
    if owns_embedding and "embed_tokens.weight" not in state["draft_state_dict"]:
        if not embedding_source:
            raise ValueError(
                "checkpoint has no embed_tokens.weight (draft checkpoints "
                "exclude the frozen embedding); pass embedding_source=<target "
                "model path> so the export ships the real embedding"
            )
        load_embedding = getattr(model, "load_embedding", None)
        if load_embedding is not None:
            load_embedding(embedding_source, embedding_key=embedding_key)
    if (
        owns_embedding
        and "embed_tokens.weight" not in full_state
        and "embed_tokens.weight" not in state["draft_state_dict"]
    ):
        if not embedding_source:
            raise ValueError(
                "checkpoint does not contain embed_tokens.weight; pass "
                "embedding_source=<target model path>"
            )
        full_state["embed_tokens.weight"] = _load_embedding_tensor(
            embedding_source, embedding_key
        )
    # Preserve checkpoint weights at their original precision, but keep the
    # mapping explicitly loaded by materialize_draft when one was requested.
    full_state.update(
        {
            key: value
            for key, value in state["draft_state_dict"].items()
            if not (vocab_mapping_path and key in {"t2d", "d2t"})
        }
    )
    model.save_pretrained(output_dir, state_dict=full_state)
    apply_legacy_rope_scaling(output_dir)
    return output_dir


HF_WEIGHTS_INDEX = "model.safetensors.index.json"


def write_hf_draft_dir(
    draft_state: Dict[str, torch.Tensor],
    config,
    output_dir: str,
    *,
    max_shard_bytes: int = 5 << 30,
) -> str:
    """Write a draft state dict and its config as an HF directory, directly.

    The same layout ``save_pretrained`` produces, without building a model to
    carry the weights: on a ~20B-parameter drafter the constructor's two random
    initializations and the ``load_state_dict`` copy are most of an export, and
    every one of those values is overwritten anyway. Keys and dtypes are the
    checkpoint's own, so the caller must hand over a complete draft state (one
    that ``materialize_draft`` would accept without tolerated gaps).

    Written into a sibling temporary directory and renamed into place, so a
    reader never sees a half-written export.
    """
    from safetensors.torch import save_file

    parent = os.path.dirname(os.path.abspath(output_dir))
    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".hf-export-", dir=parent)
    try:
        names = sorted(draft_state)
        shards: List[List[str]] = []
        current: List[str] = []
        current_bytes = 0
        for name in names:
            tensor = draft_state[name]
            nbytes = tensor.numel() * tensor.element_size()
            if current and current_bytes + nbytes > max_shard_bytes:
                shards.append(current)
                current, current_bytes = [], 0
            current.append(name)
            current_bytes += nbytes
        if current:
            shards.append(current)

        weight_map: Dict[str, str] = {}
        total_size = 0
        seen_storages = set()
        for index, shard in enumerate(shards):
            filename = f"model-{index + 1:05d}-of-{len(shards):05d}.safetensors"
            payload = {}
            for name in shard:
                tensor = draft_state[name].detach()
                if tensor.device.type != "cpu":
                    tensor = tensor.cpu()
                # safetensors refuses tensors that share memory; a checkpoint
                # may alias (tied weights, views), so give repeats their own.
                storage = tensor.untyped_storage().data_ptr()
                if storage in seen_storages:
                    tensor = tensor.clone()
                else:
                    seen_storages.add(storage)
                payload[name] = tensor.contiguous()
                weight_map[name] = filename
                total_size += tensor.numel() * tensor.element_size()
            save_file(
                payload, os.path.join(staging, filename), metadata={"format": "pt"}
            )
            del payload
        with open(os.path.join(staging, HF_WEIGHTS_INDEX), "w", encoding="utf-8") as h:
            json.dump(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                h,
                indent=2,
                sort_keys=True,
            )
            h.write("\n")

        config = copy.deepcopy(config)
        # Training-only construction switches must not reach a served config.
        for key in [k for k in vars(config) if k.startswith("_specforge")]:
            delattr(config, key)
        config.save_pretrained(staging)
        apply_legacy_rope_scaling(staging)

        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir)
        os.rename(staging, output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output_dir


def export_checkpoint_dir_to_hf(checkpoint_dir: str, config, output_dir: str) -> str:
    """Export a just-saved checkpoint directory, consolidating EP expert shards."""

    state = resolve_training_state(checkpoint_dir)
    return write_hf_draft_dir(state["draft_state_dict"], config, output_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=export_to_hf.__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--draft-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab-mapping", default=None)
    parser.add_argument(
        "--embedding-source",
        default=None,
        help="target model path/dir supplying the frozen embedding "
        "(required unless the checkpoint carries embed_tokens.weight)",
    )
    parser.add_argument("--embedding-key", default="model.embed_tokens.weight")
    args = parser.parse_args(argv)
    out = export_to_hf(
        args.checkpoint,
        args.draft_config,
        args.output_dir,
        vocab_mapping_path=args.vocab_mapping,
        embedding_source=args.embedding_source,
        embedding_key=args.embedding_key,
    )
    print(f"exported HF draft to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
