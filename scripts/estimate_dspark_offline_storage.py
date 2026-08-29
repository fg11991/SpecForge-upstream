#!/usr/bin/env python3
"""Estimate DSpark offline-feature storage from actual preformatted lengths.

The calculation mirrors SpecForge's capture path: tokenize and truncate each
``text`` row, shuffle the dataset, shard it across DP ranks, drop incomplete
batches, and pad every saved sample to the longest sequence in its capture
batch. DSpark persists five auxiliary layers, one target last layer, input IDs,
and the loss mask.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specforge.utils import load_tokenizer  # noqa: E402


DSPARK_AUX_LAYERS = 5
INT64_BYTES = 8
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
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


def tokenize_line(
    item: tuple[int, bytes],
    *,
    tokenizer,
    text_key: str,
) -> tuple[str, int, Optional[int], Optional[str]]:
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
        length = len(tokenizer.encode(text, add_special_tokens=False))
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError, ValueError) as exc:
        warning = f"WARNING line {line_number}: skipped: {exc}"
        return "error", size, None, warning
    return "valid", size, length, None


def collect_token_lengths(
    path: Path,
    *,
    tokenizer,
    text_key: str,
    num_workers: int,
    chunk_size: int,
    limit: Optional[int],
    show_progress: bool,
) -> tuple[list[int], int, int]:
    lengths = []
    blank = skipped = 0
    worker = partial(tokenize_line, tokenizer=tokenizer, text_key=text_key)

    with path.open("rb") as stream, ThreadPoolExecutor(
        max_workers=num_workers
    ) as executor, tqdm(
        total=None if limit is not None else path.stat().st_size,
        desc="Tokenizing JSONL",
        unit="B",
        unit_scale=True,
        disable=not show_progress,
    ) as progress:
        numbered_lines = enumerate(stream, 1)
        while limit is None or len(lengths) < limit:
            batch_size = chunk_size
            if limit is not None:
                batch_size = min(batch_size, limit - len(lengths))
            batch = list(islice(numbered_lines, batch_size))
            if not batch:
                break
            for status, size, length, warning in executor.map(worker, batch):
                progress.update(size)
                if status == "blank":
                    blank += 1
                elif status == "error":
                    skipped += 1
                    tqdm.write(warning or "WARNING: skipped row", file=sys.stderr)
                else:
                    assert length is not None
                    lengths.append(length)
                    if limit is not None and len(lengths) >= limit:
                        break
    return lengths, blank, skipped


def batch_padded_layout(
    lengths: list[int],
    *,
    batch_size: int,
    dp_size: int,
) -> tuple[int, int, int, int, int, int]:
    """Return saved samples/slots, batches, sampler copies, and dropped rows."""

    samples_per_rank = math.ceil(len(lengths) / dp_size)
    sampler_total = samples_per_rank * dp_size
    sampler_copies = sampler_total - len(lengths)
    if sampler_copies:
        repeats = math.ceil(sampler_copies / len(lengths))
        sampler_lengths = lengths + (lengths * repeats)[:sampler_copies]
    else:
        sampler_lengths = lengths

    saved_samples = unpadded_slots = padded_slots = capture_batches = 0
    for rank in range(dp_size):
        rank_lengths = sampler_lengths[rank:sampler_total:dp_size]
        usable = (len(rank_lengths) // batch_size) * batch_size
        for start in range(0, usable, batch_size):
            batch = rank_lengths[start : start + batch_size]
            unpadded_slots += sum(batch)
            padded_slots += max(batch) * len(batch)
            saved_samples += len(batch)
            capture_batches += 1

    dataloader_dropped = sampler_total - saved_samples
    return (
        saved_samples,
        unpadded_slots,
        padded_slots,
        capture_batches,
        sampler_copies,
        dataloader_dropped,
    )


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
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--seq-len", required=True, type=positive_int)
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=32,
        help="prepare_hidden_states capture batch size (default: 32)",
    )
    parser.add_argument(
        "--dp-size",
        type=positive_int,
        default=1,
        help="World size divided by prepare_hidden_states --tp-size (default: 1)",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Dataset shuffle seed used by SpecForge preprocessing (default: 42)",
    )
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
        help="Cap valid source rows like prepare_hidden_states --num-samples",
    )
    parser.add_argument(
        "--keep-rate",
        type=fraction,
        default=1.0,
        help="Estimated fraction surviving later filtering (default: 1)",
    )
    parser.add_argument(
        "--archive-overhead-bytes",
        type=positive_int,
        default=4096,
        help="Estimated torch.save/filesystem overhead per file (default: 4096)",
    )
    parser.add_argument(
        "--compression-ratio",
        type=fraction,
        help="Expected .ckpt.gz size divided by uncompressed size",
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


def main() -> int:
    args = parse_args()
    data_path = args.data_path.expanduser().resolve()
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

    tokenizer = load_tokenizer(
        args.tokenizer_path,
        trust_remote_code=args.trust_remote_code,
    )
    source_lengths, blank_rows, skipped_rows = collect_token_lengths(
        data_path,
        tokenizer=tokenizer,
        text_key=args.text_key,
        num_workers=args.num_workers,
        chunk_size=args.chunk_size,
        limit=args.num_samples,
        show_progress=not args.no_progress,
    )
    if not source_lengths:
        raise SystemExit("no valid preformatted rows were found")

    selected_rows = len(source_lengths)
    raw_total_tokens = sum(source_lengths)
    rows_exceeding_limit = sum(length > args.seq_len for length in source_lengths)
    lengths = [min(length, args.seq_len) for length in source_lengths]
    discarded_tokens = raw_total_tokens - sum(lengths)

    permutation = np.random.default_rng(args.shuffle_seed).permutation(len(lengths))
    lengths = [lengths[int(index)] for index in permutation]
    kept_samples = round(len(lengths) * args.keep_rate)
    lengths = lengths[:kept_samples]
    if not lengths:
        raise SystemExit("keep-rate left no samples to estimate")
    (
        saved_samples,
        unpadded_token_slots,
        padded_token_slots,
        capture_batches,
        sampler_copies,
        dataloader_dropped,
    ) = batch_padded_layout(
        lengths,
        batch_size=args.batch_size,
        dp_size=args.dp_size,
    )
    if saved_samples == 0:
        raise SystemExit(
            "DataLoader would save zero samples: each DP rank receives fewer "
            "rows than --batch-size while drop_last=True"
        )

    hidden_bytes = DTYPE_BYTES[args.dtype]
    aux_bytes = (
        padded_token_slots * DSPARK_AUX_LAYERS * hidden_size * hidden_bytes
    )
    last_layer_bytes = padded_token_slots * hidden_size * hidden_bytes
    token_bytes = padded_token_slots * INT64_BYTES
    mask_bytes = padded_token_slots * INT64_BYTES
    tensor_bytes = aux_bytes + last_layer_bytes + token_bytes + mask_bytes
    archive_bytes = saved_samples * args.archive_overhead_bytes
    total_bytes = tensor_bytes + archive_bytes
    retained_token_slots = sum(lengths)

    print("DSpark offline storage estimate")
    print(f"  dataset                    : {data_path}")
    print(f"  valid source rows           : {selected_rows:,}")
    print(f"  rows after keep-rate        : {len(lengths):,}")
    print(f"  blank / skipped rows        : {blank_rows:,} / {skipped_rows:,}")
    print(f"  raw average tokens          : {raw_total_tokens / selected_rows:,.2f}")
    print(f"  truncation limit            : {args.seq_len:,}")
    print(f"  rows exceeding limit        : {rows_exceeding_limit:,}")
    print(f"  tokens removed by truncation: {discarded_tokens:,}")
    print(
        f"  average after truncation    : "
        f"{retained_token_slots / len(lengths):,.2f}"
    )
    print(f"  capture batch / DP size     : {args.batch_size:,} / {args.dp_size:,}")
    print(f"  capture batches             : {capture_batches:,}")
    print(f"  sampler padding copies      : {sampler_copies:,}")
    print(f"  rows dropped by DataLoader  : {dataloader_dropped:,}")
    print(f"  estimated saved files       : {saved_samples:,}")
    print(f"  saved unpadded token slots   : {unpadded_token_slots:,}")
    print(f"  batch-padded token slots    : {padded_token_slots:,}")
    print(f"  average saved length/file   : {padded_token_slots / saved_samples:,.2f}")
    print(
        f"  dynamic-padding overhead    : "
        f"{(padded_token_slots / unpadded_token_slots - 1) * 100:,.2f}%"
    )
    print(f"  target hidden size          : {hidden_size:,}")
    print(f"  hidden-state dtype          : {args.dtype} ({hidden_bytes} bytes)")
    print(f"  auxiliary hidden states     : {format_bytes(aux_bytes)} (5 layers)")
    print(f"  target last hidden state    : {format_bytes(last_layer_bytes)} (1 layer)")
    print(f"  input_ids                   : {format_bytes(token_bytes)} (int64)")
    print(f"  loss_mask                   : {format_bytes(mask_bytes)} (int64)")
    print(f"  raw tensor payload          : {format_bytes(tensor_bytes)}")
    print(f"  archive/filesystem overhead : {format_bytes(archive_bytes)} (estimate)")
    print(f"  estimated total             : {format_bytes(total_bytes)}")
    print(f"  estimated total bytes       : {total_bytes:,}")

    if args.compression_ratio is not None:
        compressed = total_bytes * args.compression_ratio
        print(
            f"  compressed total            : {format_bytes(compressed)} "
            f"(ratio={args.compression_ratio:.3f})"
        )
    else:
        print("  compressed total            : pass a measured --compression-ratio")

    print(
        "\nNote: lengths are measured from actual preformatted text. SpecForge "
        "saves every sample at its capture batch's padded length, not always at "
        "--seq-len and not at each sample's unpadded length. gzip size and "
        "torch.save metadata remain estimates."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
