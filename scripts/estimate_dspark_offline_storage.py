#!/usr/bin/env python3
"""Estimate disk space for DSpark offline features produced from a JSONL file.

The estimator mirrors SpecForge's DSpark offline capture schema:

* ``hidden_states``: five auxiliary target layers concatenated as [1, L, 5H]
* ``target_last_hidden_states``: final target layer as [1, L, H]
* ``input_ids`` and ``loss_mask``: int64 tensors with L elements each

It assumes every persisted sample has the requested sequence length. This is a
useful upper-bound estimate when ``--seq-len`` is the preprocessing max length;
actual storage can be lower when batches contain shorter sequences.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, Union

from tqdm import tqdm


DSPARK_AUX_LAYERS = 5
INT64_BYTES = 8
DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
}
DEFAULT_NUM_WORKERS = min(8, os.cpu_count() or 1)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def fraction(value: str) -> float:
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("must be in the interval (0, 1]")
    return parsed


def resolve_hidden_size(source: str) -> int:
    path = Path(source).expanduser()
    if path.is_dir():
        path = path / "config.json"
    try:
        config: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read target config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid target config JSON {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"target config {path} must contain a JSON object")
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        config = text_config
    hidden_size = config.get("hidden_size")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int):
        raise ValueError(f"target config {path} has no integer hidden_size")
    if hidden_size <= 0:
        raise ValueError(f"target config {path} has invalid hidden_size={hidden_size}")
    return hidden_size


def classify_jsonl_line(line: bytes) -> tuple[str, int]:
    size = len(line)
    if not line.strip():
        return "blank", size
    try:
        row = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return "invalid", size
    return ("valid" if isinstance(row, dict) else "invalid"), size


def count_jsonl_rows(
    path: Path,
    *,
    num_workers: int,
    chunk_size: int,
    show_progress: bool,
) -> tuple[int, int, int]:
    """Return (JSON-object rows, blank rows, malformed/non-object rows)."""

    valid = blank = invalid = 0
    with path.open("rb") as stream, ThreadPoolExecutor(
        max_workers=num_workers
    ) as executor, tqdm(
        total=path.stat().st_size,
        desc="Scanning JSONL",
        unit="B",
        unit_scale=True,
        disable=not show_progress,
    ) as progress:
        while True:
            lines = list(islice(stream, chunk_size))
            if not lines:
                break
            for status, size in executor.map(classify_jsonl_line, lines):
                if status == "valid":
                    valid += 1
                elif status == "blank":
                    blank += 1
                else:
                    invalid += 1
                progress.update(size)
    return valid, blank, invalid


def format_bytes(value: Union[int, float]) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    amount = float(value)
    for unit in units[:-1]:
        if abs(amount) < 1024:
            return f"{amount:,.2f} {unit}"
        amount /= 1024
    return f"{amount:,.2f} {units[-1]}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument("--seq-len", required=True, type=positive_int)
    hidden_size = parser.add_mutually_exclusive_group(required=True)
    hidden_size.add_argument("--hidden-size", type=positive_int)
    hidden_size.add_argument(
        "--target-config",
        help="Target model directory or config.json used to read hidden_size",
    )
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_BYTES),
        default="bfloat16",
        help="Persisted hidden-state dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        help="Cap the JSONL row count like prepare_hidden_states --num-samples",
    )
    parser.add_argument(
        "--keep-rate",
        type=fraction,
        default=1.0,
        help="Estimated fraction surviving preprocessing/filtering (default: 1)",
    )
    parser.add_argument(
        "--archive-overhead-bytes",
        type=positive_int,
        default=4096,
        help="Estimated torch.save/filesystem overhead per sample (default: 4096)",
    )
    parser.add_argument(
        "--compression-ratio",
        type=fraction,
        help=(
            "Optional expected .ckpt.gz size divided by uncompressed size; "
            "omit when compression behavior has not been measured"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=positive_int,
        default=DEFAULT_NUM_WORKERS,
        help=f"JSON parsing threads (default: {DEFAULT_NUM_WORKERS})",
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=4096,
        help="Lines submitted to the thread pool at a time (default: 4096)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the progress bar",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = args.data_path.expanduser()
    if not data_path.is_file():
        raise SystemExit(f"data path is not a file: {data_path}")

    try:
        hidden_size = (
            args.hidden_size
            if args.hidden_size is not None
            else resolve_hidden_size(args.target_config)
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    valid_rows, blank_rows, invalid_rows = count_jsonl_rows(
        data_path,
        num_workers=args.num_workers,
        chunk_size=args.chunk_size,
        show_progress=not args.no_progress,
    )
    selected_rows = valid_rows
    if args.num_samples is not None:
        selected_rows = min(selected_rows, args.num_samples)
    estimated_samples = round(selected_rows * args.keep_rate)

    hidden_bytes = DTYPE_BYTES[args.dtype]
    aux_bytes = (
        args.seq_len * DSPARK_AUX_LAYERS * hidden_size * hidden_bytes
    )
    last_layer_bytes = args.seq_len * hidden_size * hidden_bytes
    token_bytes = args.seq_len * INT64_BYTES
    mask_bytes = args.seq_len * INT64_BYTES
    tensor_bytes = aux_bytes + last_layer_bytes + token_bytes + mask_bytes
    per_sample_bytes = tensor_bytes + args.archive_overhead_bytes
    total_bytes = per_sample_bytes * estimated_samples

    print("DSpark offline storage estimate")
    print(f"  dataset                    : {data_path}")
    print(f"  valid JSON-object rows      : {valid_rows:,}")
    print(f"  blank / invalid rows        : {blank_rows:,} / {invalid_rows:,}")
    print(f"  selected rows               : {selected_rows:,}")
    print(f"  estimated persisted samples : {estimated_samples:,}")
    print(f"  assumed sequence length     : {args.seq_len:,}")
    print(f"  target hidden size          : {hidden_size:,}")
    print(f"  hidden-state dtype          : {args.dtype} ({hidden_bytes} bytes)")
    print(f"  auxiliary hidden states     : {format_bytes(aux_bytes)} (5 layers)")
    print(f"  target last hidden state    : {format_bytes(last_layer_bytes)} (1 layer)")
    print(f"  input_ids                   : {format_bytes(token_bytes)} (int64)")
    print(f"  loss_mask                   : {format_bytes(mask_bytes)} (int64)")
    print(f"  raw tensor payload/sample   : {format_bytes(tensor_bytes)}")
    print(
        "  archive overhead/sample     : "
        f"{format_bytes(args.archive_overhead_bytes)} (estimate)"
    )
    print(f"  estimated total             : {format_bytes(total_bytes)}")
    print(f"  estimated total bytes       : {total_bytes:,}")

    if args.compression_ratio is not None:
        compressed = total_bytes * args.compression_ratio
        print(
            f"  compressed total            : {format_bytes(compressed)} "
            f"(ratio={args.compression_ratio:.3f})"
        )
    else:
        print(
            "  compressed total            : not estimated; pass a measured "
            "--compression-ratio"
        )

    print(
        "\nNote: this assumes every saved sample has --seq-len tokens. "
        "SpecForge pads to the longest sequence in each capture batch, so actual "
        "usage depends on the batch length distribution. The vocabulary mapping "
        "and directory metadata are not included."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
