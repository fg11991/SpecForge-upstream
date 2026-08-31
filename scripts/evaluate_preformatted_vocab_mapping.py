#!/usr/bin/env python3
"""Evaluate vocabulary-mapping coverage on preformatted training JSONL.

The source is tokenized with the same Hugging Face Dataset pipeline used by
training. Loss-bearing token frequencies are then accumulated batch by batch
with ``torch.bincount``. This deliberately avoids a per-line thread pool:
tokenizers and PyTorch have their own native parallel runtimes, so nesting them
inside Python threads can exhaust the process/thread limit on large corpora.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_vocab_mapping import tally_loss_tokens  # noqa: E402
from specforge.core.compact_teacher import (  # noqa: E402
    validate_vocab_mapping_consistency,
)
from specforge.data.preprocessing import build_eagle3_dataset  # noqa: E402
from specforge.utils import load_tokenizer  # noqa: E402


LOGGER = logging.getLogger(__name__)
DEFAULT_NUM_PROC = min(8, os.cpu_count() or 1)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def comma_separated_positive_ints(value: str) -> list[int]:
    values = [positive_int(item.strip()) for item in value.split(",")]
    if not values:
        raise argparse.ArgumentTypeError("must contain at least one integer")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--chat-template", required=True)
    parser.add_argument("--max-length", required=True, type=positive_int)
    parser.add_argument("--text-key", default="text")
    parser.add_argument(
        "--vocab-mapping-path",
        type=Path,
        help="Existing torch file containing boolean t2d and integer d2t",
    )
    parser.add_argument(
        "--draft-vocab-size",
        type=comma_separated_positive_ints,
        help="One size or comma-separated sizes for corpus-optimal top-K coverage",
    )
    parser.add_argument(
        "--draft-model-config",
        type=Path,
        help="Read vocab_size and the default draft_vocab_size from this config",
    )
    parser.add_argument(
        "--minimum-valid-tokens",
        type=nonnegative_int,
        help="Mirror prepare_hidden_states filtering on loss-mask token count",
    )
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        help="Cap valid source rows before trainable-token filtering",
    )
    parser.add_argument(
        "--build-dataset-num-proc",
        type=positive_int,
        default=DEFAULT_NUM_PROC,
        help=f"Dataset tokenization worker processes (default: {DEFAULT_NUM_PROC})",
    )
    parser.add_argument(
        "--dataset-cache-dir",
        type=Path,
        default=Path("./cache"),
        help="Root for Hugging Face and processed-dataset caches",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def iter_preformatted_rows(file_path: str, text_key: str):
    """Yield valid preformatted rows without constructing Python line batches."""
    with open(file_path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                LOGGER.warning("Line %d: invalid JSON; skipped: %s", line_number, exc)
                continue
            text = row.get(text_key) if isinstance(row, dict) else None
            if not isinstance(text, str) or not text:
                LOGGER.warning(
                    "Line %d: %r must be a non-empty string; skipped",
                    line_number,
                    text_key,
                )
                continue
            yield {"text": text}


def dataset_cache_key(args: argparse.Namespace, data_path: Path) -> str:
    stat = data_path.stat()
    identity = json.dumps(
        {
            "path": str(data_path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "tokenizer": args.tokenizer_path,
            "chat_template": args.chat_template,
            "max_length": args.max_length,
            "text_key": args.text_key,
            "minimum_valid_tokens": args.minimum_valid_tokens,
            "num_samples": args.num_samples,
        },
        sort_keys=True,
    )
    return hashlib.sha256(identity.encode()).hexdigest()


def build_tokenized_dataset(
    args: argparse.Namespace,
    *,
    data_path: Path,
    tokenizer,
):
    """Run the same cached, process-based tokenization path as training."""
    from datasets import Dataset

    cache_root = args.dataset_cache_dir.expanduser().resolve()
    dataset = Dataset.from_generator(
        generator=iter_preformatted_rows,
        gen_kwargs={"file_path": str(data_path), "text_key": args.text_key},
        cache_dir=str(cache_root / "hf_dataset"),
        num_proc=min(args.build_dataset_num_proc, 32),
    )
    source_rows = len(dataset)
    if args.num_samples is not None:
        dataset = dataset.select(range(min(args.num_samples, source_rows)))
    selected_rows = len(dataset)
    processed = build_eagle3_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        chat_template=args.chat_template,
        max_length=args.max_length,
        cache_dir=str(cache_root / "processed_dataset"),
        cache_key=dataset_cache_key(args, data_path),
        is_preformatted=True,
        num_proc=args.build_dataset_num_proc,
        minimum_valid_tokens=args.minimum_valid_tokens,
    )
    return processed, source_rows, selected_rows


def load_mapping(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"cannot load vocab mapping {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"vocab mapping {path} must contain a dictionary")
    t2d = payload.get("t2d")
    d2t = payload.get("d2t")
    if not isinstance(t2d, torch.Tensor) or not isinstance(d2t, torch.Tensor):
        raise ValueError(f"vocab mapping {path} must contain tensor t2d and d2t")
    validate_vocab_mapping_consistency(t2d, d2t)
    return t2d.to(dtype=torch.bool, device="cpu"), d2t.to(device="cpu")


def load_draft_config(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    try:
        payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read draft model config: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"draft model config {path} must contain an object")
    return payload


def resolve_draft_sizes(args: argparse.Namespace, config: dict) -> list[int]:
    if args.draft_vocab_size:
        return args.draft_vocab_size
    if not config:
        return []
    value = config.get("draft_vocab_size")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"{args.draft_model_config} has no positive draft_vocab_size"
        )
    return [value]


def resolve_vocab_size(
    *,
    tokenizer,
    config: dict,
    t2d: Optional[torch.Tensor],
) -> int:
    candidates = []
    if t2d is not None:
        candidates.append(("mapping", t2d.numel()))
    configured = config.get("vocab_size")
    if configured is not None:
        if (
            isinstance(configured, bool)
            or not isinstance(configured, int)
            or configured <= 0
        ):
            raise ValueError("draft model config vocab_size must be a positive integer")
        candidates.append(("draft config", configured))
    if len({size for _, size in candidates}) > 1:
        details = ", ".join(f"{source}={size}" for source, size in candidates)
        raise ValueError(f"vocabulary sizes disagree: {details}")
    if candidates:
        return candidates[0][1]
    return len(tokenizer)


def mapping_coverage(counts: Counter, selected_ids: set[int]) -> tuple[int, int]:
    mapped_occurrences = sum(
        frequency for token_id, frequency in counts.items() if token_id in selected_ids
    )
    mapped_distinct = sum(token_id in selected_ids for token_id in counts)
    return mapped_occurrences, mapped_distinct


def print_coverage(
    *,
    label: str,
    counts: Counter,
    selected_ids: set[int],
    mapping_size: Optional[int] = None,
) -> None:
    total_occurrences = sum(counts.values())
    total_distinct = len(counts)
    mapped_occurrences, mapped_distinct = mapping_coverage(counts, selected_ids)
    print(f"\n{label}")
    print(
        f"  selected vocabulary tokens : "
        f"{mapping_size if mapping_size is not None else len(selected_ids):,}"
    )
    print(f"  mapped training tokens      : {mapped_occurrences:,}")
    print(f"  unmapped training tokens    : {total_occurrences - mapped_occurrences:,}")
    occurrence_rate = mapped_occurrences / total_occurrences
    print(f"  token-frequency mapping rate: {occurrence_rate:.4%}")
    print(f"  mapped distinct tokens      : {mapped_distinct:,} / {total_distinct:,}")
    print(f"  distinct-token mapping rate : {mapped_distinct / total_distinct:.4%}")


def main() -> int:
    args = parse_args()
    data_path = args.data_path.expanduser().resolve()
    if not data_path.is_file():
        raise SystemExit(f"data path is not a file: {data_path}")
    if args.vocab_mapping_path is None and not (
        args.draft_vocab_size or args.draft_model_config
    ):
        raise SystemExit(
            "pass --vocab-mapping-path, --draft-vocab-size, or "
            "--draft-model-config"
        )

    try:
        config = load_draft_config(args.draft_model_config)
        draft_sizes = resolve_draft_sizes(args, config)
        t2d = None
        mapping_path = None
        if args.vocab_mapping_path is not None:
            mapping_path = args.vocab_mapping_path.expanduser().resolve()
            t2d, _d2t = load_mapping(mapping_path)
        tokenizer = load_tokenizer(
            args.tokenizer_path,
            trust_remote_code=args.trust_remote_code,
        )
        vocab_size = resolve_vocab_size(tokenizer=tokenizer, config=config, t2d=t2d)
        for size in draft_sizes:
            if size > vocab_size:
                raise ValueError(
                    f"draft_vocab_size {size} exceeds vocabulary size {vocab_size}"
                )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    processed, source_rows, selected_rows = build_tokenized_dataset(
        args,
        data_path=data_path,
        tokenizer=tokenizer,
    )
    counts = tally_loss_tokens(processed, vocab_size=vocab_size)
    total_tokens = sum(counts.values())
    if total_tokens == 0:
        raise SystemExit("no loss-bearing tokens were found")

    print("Preformatted vocabulary-mapping evaluation")
    print(f"  dataset                     : {data_path}")
    print(f"  valid source rows           : {source_rows:,}")
    print(f"  source rows selected        : {selected_rows:,}")
    print(f"  rows after token filtering  : {len(processed):,}")
    print(f"  loss-bearing tokens         : {total_tokens:,}")
    print(f"  distinct loss-bearing tokens: {len(counts):,}")

    if t2d is not None:
        selected_ids = set(torch.nonzero(t2d, as_tuple=False).flatten().tolist())
        print_coverage(
            label=f"Existing mapping: {mapping_path}",
            counts=counts,
            selected_ids=selected_ids,
        )

    for size in draft_sizes:
        selected_ids = {
            token_id for token_id, _frequency in counts.most_common(size)
        }
        print_coverage(
            label=f"Corpus-optimal top-{size:,} mapping",
            counts=counts,
            selected_ids=selected_ids,
            mapping_size=size,
        )

    print(
        "\nThe token-frequency mapping rate is SpecForge's mapping coverage "
        "metric and an upper bound on acceptance at vocabulary-mapped positions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
