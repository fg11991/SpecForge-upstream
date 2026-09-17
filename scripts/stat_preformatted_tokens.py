#!/usr/bin/env python3
"""Count token lengths in a preformatted JSONL dataset.

Each valid row must contain a non-empty ``text`` string. Tokenization uses the
target tokenizer with ``add_special_tokens=False``, matching SpecForge's
preformatted preprocessing path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Optional

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specforge.utils import load_tokenizer  # noqa: E402


DEFAULT_NUM_WORKERS = min(8, os.cpu_count() or 1)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        "--input-path",
        dest="data_path",
        required=True,
        type=Path,
        help="Preformatted JSONL file",
    )
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--text-key", default="text")
    parser.add_argument(
        "--max-length",
        type=positive_int,
        help="Also report lengths after truncating to this token count",
    )
    parser.add_argument(
        "--limit",
        type=positive_int,
        help="Count at most this many valid rows",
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
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the progress bar",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def count_line_tokens(
    item: tuple[int, bytes],
    *,
    tokenizer,
    text_key: str,
) -> tuple[str, int, Optional[int], Optional[str]]:
    """Return status, source bytes, token count, and an optional warning."""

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
        token_count = len(tokenizer.encode(text, add_special_tokens=False))
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError, ValueError) as exc:
        warning = f"WARNING line {line_number}: skipped: {exc}"
        return "error", size, None, warning

    return "valid", size, token_count, None


def main() -> int:
    args = parse_args()
    data_path = args.data_path.expanduser().resolve()
    if not data_path.is_file():
        raise SystemExit(f"data path is not a file: {data_path}")

    tokenizer = load_tokenizer(
        args.tokenizer_path,
        trust_remote_code=args.trust_remote_code,
    )
    worker = partial(
        count_line_tokens,
        tokenizer=tokenizer,
        text_key=args.text_key,
    )

    valid = skipped = blank = 0
    total_tokens = 0
    minimum_tokens = None
    maximum_tokens = None
    truncated_total = 0
    truncated_samples = 0

    with data_path.open("rb") as stream, ThreadPoolExecutor(
        max_workers=args.num_workers
    ) as executor, tqdm(
        total=None if args.limit is not None else data_path.stat().st_size,
        desc="Tokenizing JSONL",
        unit="B",
        unit_scale=True,
        disable=args.no_progress,
    ) as progress:
        numbered_lines = enumerate(stream, 1)
        while args.limit is None or valid < args.limit:
            batch_size = args.chunk_size
            if args.limit is not None:
                batch_size = min(batch_size, args.limit - valid)
            batch = list(islice(numbered_lines, batch_size))
            if not batch:
                break

            for status, size, token_count, warning in executor.map(worker, batch):
                progress.update(size)
                if status == "blank":
                    blank += 1
                    continue
                if status == "error":
                    skipped += 1
                    tqdm.write(warning or "WARNING: skipped row", file=sys.stderr)
                    continue

                assert token_count is not None
                valid += 1
                total_tokens += token_count
                minimum_tokens = (
                    token_count
                    if minimum_tokens is None
                    else min(minimum_tokens, token_count)
                )
                maximum_tokens = (
                    token_count
                    if maximum_tokens is None
                    else max(maximum_tokens, token_count)
                )
                if args.max_length is not None:
                    truncated_total += min(token_count, args.max_length)
                    if token_count > args.max_length:
                        truncated_samples += 1
                if args.limit is not None and valid >= args.limit:
                    break

    if valid == 0:
        raise SystemExit("no valid preformatted rows were found")

    print("Preformatted token statistics")
    print(f"  dataset                : {data_path}")
    print(f"  tokenizer              : {args.tokenizer_path}")
    print(f"  valid rows             : {valid:,}")
    print(f"  blank / skipped rows   : {blank:,} / {skipped:,}")
    print(f"  total tokens           : {total_tokens:,}")
    print(f"  average tokens / row   : {total_tokens / valid:,.2f}")
    print(f"  minimum tokens / row   : {minimum_tokens:,}")
    print(f"  maximum tokens / row   : {maximum_tokens:,}")

    if args.max_length is not None:
        discarded_tokens = total_tokens - truncated_total
        print(f"  max length             : {args.max_length:,}")
        print(f"  rows exceeding max     : {truncated_samples:,}")
        print(f"  truncated total tokens : {truncated_total:,}")
        print(f"  truncated average      : {truncated_total / valid:,.2f}")
        print(f"  discarded tokens       : {discarded_tokens:,}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
