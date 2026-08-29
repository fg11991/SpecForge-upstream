#!/usr/bin/env python3
"""Evaluate vocabulary-mapping coverage on a preformatted training JSONL.

SpecForge builds vocabulary mappings from loss-bearing tokens only. This script
reproduces preformatted tokenization and loss-mask generation, then reports the
frequency-weighted mapping rate and distinct-token coverage for either an
existing ``t2d/d2t`` file or one or more hypothetical top-K vocabulary sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specforge.core.compact_teacher import (  # noqa: E402
    validate_vocab_mapping_consistency,
)
from specforge.data.parse import (  # noqa: E402
    GeneralParser,
    GLMParser,
    HarmonyParser,
    ThinkingParser,
)
from specforge.data.template import TEMPLATE_REGISTRY  # noqa: E402
from specforge.utils import load_tokenizer  # noqa: E402


PARSER_TYPES = {
    "general": GeneralParser,
    "thinking": ThinkingParser,
    "glm": GLMParser,
    "openai-harmony": HarmonyParser,
}
DEFAULT_NUM_WORKERS = min(8, os.cpu_count() or 1)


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
    try:
        values = [positive_int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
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
        help="Read draft_vocab_size from this config when no size is passed",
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
        "--num-workers",
        type=positive_int,
        default=DEFAULT_NUM_WORKERS,
        help=f"Tokenization threads (default: {DEFAULT_NUM_WORKERS})",
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=256,
        help="Lines submitted to the thread pool at a time (default: 256)",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def build_parser(tokenizer, template_name: str):
    try:
        template = TEMPLATE_REGISTRY.get(template_name)
    except KeyError as exc:
        available = ", ".join(TEMPLATE_REGISTRY.get_all_template_names())
        raise ValueError(
            f"unknown chat template {template_name!r}; available: {available}"
        ) from exc
    parser_class = PARSER_TYPES.get(template.parser_type)
    if parser_class is None:
        raise ValueError(f"unsupported parser type {template.parser_type!r}")
    return parser_class(tokenizer, template)


def evaluate_line(
    item: tuple[int, bytes],
    *,
    parser,
    text_key: str,
    max_length: int,
    minimum_valid_tokens: Optional[int],
) -> tuple[str, int, Optional[Counter], Optional[str]]:
    line_number, line = item
    size = len(line)
    if not line.strip():
        return "blank", size, None, None

    try:
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("JSON root is not an object")
        text = row.get(text_key)
        if not isinstance(text, str) or not text:
            raise ValueError(f"{text_key!r} must be a non-empty string")
        input_ids, loss_mask = parser.parse(
            text,
            max_length,
            preformatted=True,
        )
        trainable = int(loss_mask.sum().item())
        if minimum_valid_tokens is not None and trainable < minimum_valid_tokens:
            return "filtered", size, None, None
        selected = input_ids[loss_mask.to(dtype=torch.bool)]
        if selected.numel() == 0:
            return "no-loss", size, Counter(), None
        token_ids, frequencies = selected.unique(return_counts=True)
        counts = Counter(
            {
                int(token_id): int(frequency)
                for token_id, frequency in zip(
                    token_ids.tolist(), frequencies.tolist()
                )
            }
        )
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError, ValueError) as exc:
        warning = f"WARNING line {line_number}: skipped: {exc}"
        return "error", size, None, warning
    return "included", size, counts, None


def count_loss_tokens(
    data_path: Path,
    *,
    parser,
    text_key: str,
    max_length: int,
    minimum_valid_tokens: Optional[int],
    num_samples: Optional[int],
    num_workers: int,
    chunk_size: int,
    show_progress: bool,
) -> tuple[Counter, dict[str, int]]:
    counts: Counter = Counter()
    stats = Counter()
    source_rows = 0
    worker = partial(
        evaluate_line,
        parser=parser,
        text_key=text_key,
        max_length=max_length,
        minimum_valid_tokens=minimum_valid_tokens,
    )

    with data_path.open("rb") as stream, ThreadPoolExecutor(
        max_workers=num_workers
    ) as executor, tqdm(
        total=None if num_samples is not None else data_path.stat().st_size,
        desc="Evaluating vocab mapping",
        unit="B",
        unit_scale=True,
        disable=not show_progress,
    ) as progress:
        numbered_lines = enumerate(stream, 1)
        while num_samples is None or source_rows < num_samples:
            batch_size = chunk_size
            if num_samples is not None:
                batch_size = min(batch_size, num_samples - source_rows)
            batch = list(islice(numbered_lines, batch_size))
            if not batch:
                break

            for status, size, row_counts, warning in executor.map(worker, batch):
                progress.update(size)
                stats[status] += 1
                if status == "blank":
                    continue
                if status == "error":
                    tqdm.write(warning or "WARNING: skipped row", file=sys.stderr)
                    continue

                source_rows += 1
                if row_counts:
                    counts.update(row_counts)
                if num_samples is not None and source_rows >= num_samples:
                    break

    stats["source"] = source_rows
    return counts, dict(stats)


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
    occurrence_rate = mapped_occurrences / total_occurrences
    distinct_rate = mapped_distinct / total_distinct
    print(f"\n{label}")
    print(
        f"  selected vocabulary tokens : "
        f"{mapping_size if mapping_size is not None else len(selected_ids):,}"
    )
    print(f"  mapped training tokens      : {mapped_occurrences:,}")
    print(f"  unmapped training tokens    : {total_occurrences - mapped_occurrences:,}")
    print(f"  token-frequency mapping rate: {occurrence_rate:.4%}")
    print(f"  mapped distinct tokens      : {mapped_distinct:,} / {total_distinct:,}")
    print(f"  distinct-token mapping rate : {distinct_rate:.4%}")


def resolve_draft_sizes(args: argparse.Namespace) -> list[int]:
    if args.draft_vocab_size:
        return args.draft_vocab_size
    if args.draft_model_config is None:
        return []
    try:
        config = json.loads(
            args.draft_model_config.expanduser().read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read draft model config: {exc}") from exc
    value = config.get("draft_vocab_size") if isinstance(config, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"{args.draft_model_config} has no positive draft_vocab_size"
        )
    return [value]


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

    tokenizer = load_tokenizer(
        args.tokenizer_path,
        trust_remote_code=args.trust_remote_code,
    )
    try:
        conversation_parser = build_parser(tokenizer, args.chat_template)
        draft_sizes = resolve_draft_sizes(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    counts, stats = count_loss_tokens(
        data_path,
        parser=conversation_parser,
        text_key=args.text_key,
        max_length=args.max_length,
        minimum_valid_tokens=args.minimum_valid_tokens,
        num_samples=args.num_samples,
        num_workers=args.num_workers,
        chunk_size=args.chunk_size,
        show_progress=not args.no_progress,
    )
    total_tokens = sum(counts.values())
    if total_tokens == 0:
        raise SystemExit("no loss-bearing tokens were found")

    print("Preformatted vocabulary-mapping evaluation")
    print(f"  dataset                    : {data_path}")
    print(f"  source rows evaluated       : {stats.get('source', 0):,}")
    print(f"  included rows               : {stats.get('included', 0):,}")
    print(f"  rows with zero loss tokens  : {stats.get('no-loss', 0):,}")
    print(f"  filtered rows               : {stats.get('filtered', 0):,}")
    print(f"  blank / skipped rows        : {stats.get('blank', 0):,} / {stats.get('error', 0):,}")
    print(f"  loss-bearing tokens         : {total_tokens:,}")
    print(f"  distinct loss-bearing tokens: {len(counts):,}")

    if args.vocab_mapping_path is not None:
        mapping_path = args.vocab_mapping_path.expanduser().resolve()
        try:
            t2d, _d2t = load_mapping(mapping_path)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        invalid = [token_id for token_id in counts if token_id >= t2d.numel()]
        if invalid:
            raise SystemExit(
                f"dataset token id {max(invalid)} exceeds t2d size {t2d.numel()}"
            )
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
