"""Estimate the disk an offline DSpark feature run takes, and write length-limited datasets.

The script replays what ``scripts/prepare_hidden_states.py --strategy dspark``
does to every row -- the JSONL loader, the rendering and loss mask of
``--chat-template`` with the real tokenizer, ``--max-length`` truncation,
``--minimum-valid-tokens`` and DSpark's two-adjacent-supervised-tokens filter --
and then sizes the feature files that command writes.

Each feature file is one ``torch.save`` of the DSpark capture layout:

    input_ids                  int64  [T]
    loss_mask                  int64  [T]
    hidden_states              dtype  [1, T, len(target_layer_ids) * hidden_size]
    target_last_hidden_states  dtype  [1, T, hidden_size]

For DeepSeek-V4 in bfloat16 that is 16 + 2 * (3 * 4096 + 4096) = 32784 bytes
per token. T is the sample length after ``--max-length``. With ``--batch-size``
above 1 the capture keeps the collator's padding, so T becomes the longest
sample of its batch, and ``DataLoader(drop_last=True)`` skips each rank's last
partial batch; the script reproduces prepare's sample order to account for both.

Length limits count rendered tokens before ``--max-length``: rows of
``--data-path`` files longer than ``--max-tokens`` and rows of
``--last-turn-data-path`` files longer than ``--last-turn-max-tokens`` are
dropped, or with ``truncate`` cut after the last assistant message that still
fits. Truncating a last-turn file changes which turn is supervised: the new
last assistant is one the row was not meant to train on.

With ``--output-dir`` every file is rewritten there without the rows prepare
could not use (over-length, render errors, untrainable), so prepare can run on
the new files directly.

Usage:
python scripts/estimate_offline_storage.py \
    --tokenizer-path /path/to/DeepSeek-V4-Flash-w8a8 \
    --draft-model-config configs/deepseek-v4-flash-dspark-moe.json \
    --chat-template deepseek-v4 \
    --data-path cot.jsonl nocot.jsonl \
    --last-turn-data-path trace.jsonl \
    --max-length 32768 \
    --minimum-valid-tokens 10 \
    --max-tokens 16384 \
    --last-turn-max-tokens 32768 \
    --output-dir ./cache/dataset/length_limited \
    --report-path ./storage_report.json \
    --num-workers 64
"""

import argparse
import io
import json
import math
import multiprocessing
import os
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from specforge.data.loss_mask import has_consecutive_supervised_tokens

UNBOUNDED_LENGTH = 1 << 30
TOKEN_ID_BYTES = 8  # input_ids and loss_mask reach torch.save as int64
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
LINES_PER_BLOCK = 4096
ERROR_EXAMPLES = 5
_WORKER_STACK = None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    data = parser.add_argument_group("data (same meaning as prepare_hidden_states.py)")
    data.add_argument("--data-path", nargs="+", default=[])
    data.add_argument("--last-turn-data-path", nargs="+", default=[])
    data.add_argument("--train-only-last-turn", action="store_true")
    data.add_argument("--chat-template", default="deepseek-v4")
    data.add_argument("--max-length", type=int, required=True)
    data.add_argument("--minimum-valid-tokens", type=int, default=None)
    data.add_argument("--num-samples", type=int, default=None)
    data.add_argument("--shuffle-seed", type=int, default=42)
    data.add_argument("--no-shuffle", action="store_true")

    capture = parser.add_argument_group("capture")
    capture.add_argument(
        "--tokenizer-path", required=True, help="Target model or tokenizer directory."
    )
    capture.add_argument("--trust-remote-code", action="store_true")
    capture.add_argument(
        "--draft-model-config",
        default="configs/deepseek-v4-flash-dspark-moe.json",
        help="Supplies dflash_config.target_layer_ids and hidden_size.",
    )
    capture.add_argument(
        "--target-hidden-size",
        type=int,
        default=None,
        help="Target hidden size (default: the draft config's hidden_size).",
    )
    capture.add_argument(
        "--hidden-dtype",
        choices=sorted(DTYPES),
        default="bfloat16",
        help="Dtype of the captured hidden states (the target's torch_dtype).",
    )
    capture.add_argument("--batch-size", type=int, default=1)
    capture.add_argument(
        "--dp-size",
        type=int,
        default=1,
        help="nproc_per_node / tp-size of the prepare run.",
    )

    limits = parser.add_argument_group("length limits")
    limits.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Limit (x) for --data-path rows, in rendered tokens.",
    )
    limits.add_argument(
        "--last-turn-max-tokens",
        type=int,
        default=None,
        help="Limit (y) for --last-turn-data-path rows, in rendered tokens.",
    )
    limits.add_argument("--overlength", choices=("drop", "truncate"), default="drop")
    limits.add_argument(
        "--last-turn-overlength", choices=("drop", "truncate"), default="drop"
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--output-dir",
        default=None,
        help="Write each input file's usable rows here, under the same file name.",
    )
    output.add_argument(
        "--keep-untrainable",
        action="store_true",
        help="Also write rows prepare would filter out after --max-length.",
    )
    output.add_argument("--report-path", default=None)
    output.add_argument("--num-workers", type=int, default=os.cpu_count() or 1)

    args = parser.parse_args(argv)
    if not args.data_path and not args.last_turn_data_path:
        parser.error("pass at least one of --data-path and --last-turn-data-path")
    paths = [os.path.abspath(p) for p in args.data_path + args.last_turn_data_path]
    if len(set(paths)) != len(paths):
        parser.error("each data file may be passed only once")
    for name in ("max_length", "batch_size", "dp_size", "num_workers"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    for name in ("max_tokens", "last_turn_max_tokens"):
        if getattr(args, name) is not None and getattr(args, name) < 2:
            parser.error(f"--{name.replace('_', '-')} must be at least 2")
    return args


@dataclass(frozen=True)
class SourceSpec:
    path: str
    train_only_last_turn: bool
    max_tokens: Optional[int]
    overlength: str


def resolve_sources(args: argparse.Namespace) -> List[SourceSpec]:
    sources = [
        SourceSpec(path, args.train_only_last_turn, args.max_tokens, args.overlength)
        for path in args.data_path
    ]
    sources += [
        SourceSpec(
            path, True, args.last_turn_max_tokens, args.last_turn_overlength
        )
        for path in args.last_turn_data_path
    ]
    return sources


@dataclass(frozen=True)
class FeatureLayout:
    """Byte cost of one DSpark feature file as a function of its length."""

    aux_width: int
    hidden_size: int
    dtype: torch.dtype
    per_token_bytes: int
    file_overhead_bytes: int

    @classmethod
    def build(cls, *, aux_width: int, hidden_size: int, dtype: torch.dtype):
        dtype_bytes = torch.empty((), dtype=dtype).element_size()
        per_token = 2 * TOKEN_ID_BYTES + (aux_width + hidden_size) * dtype_bytes
        # torch.save adds a zip header, the pickled dict and 64-byte record
        # alignment. Records of real feature sizes carry a few more header
        # bytes than these small probes (32 at DeepSeek-V4 widths), so pad the
        # measured maximum to keep the estimate an upper bound.
        overhead = 0
        for length in range(1, 9):
            record = {
                "input_ids": torch.zeros(length, dtype=torch.long),
                "loss_mask": torch.zeros(length, dtype=torch.long),
                "hidden_states": torch.zeros(1, length, aux_width, dtype=dtype),
                "target_last_hidden_states": torch.zeros(
                    1, length, hidden_size, dtype=dtype
                ),
            }
            stream = io.BytesIO()
            torch.save(record, stream)
            overhead = max(overhead, stream.tell() - length * per_token)
        return cls(aux_width, hidden_size, dtype, per_token, overhead + 256)

    @classmethod
    def from_draft_config(
        cls, path: str, *, hidden_size: Optional[int], dtype_name: str
    ) -> "FeatureLayout":
        with open(path, encoding="utf-8") as stream:
            config = json.load(stream)
        layers = list((config.get("dflash_config") or {}).get("target_layer_ids") or [])
        if not layers:
            raise ValueError(f"{path} defines no dflash_config.target_layer_ids")
        hidden = hidden_size or config.get("hidden_size")
        if not isinstance(hidden, int) or hidden < 1:
            raise ValueError("pass --target-hidden-size; the draft config has none")
        return cls.build(
            aux_width=len(layers) * hidden, hidden_size=hidden, dtype=DTYPES[dtype_name]
        )

    def file_bytes(self, length: int) -> int:
        return self.file_overhead_bytes + length * self.per_token_bytes


class RowResult(NamedTuple):
    status: str  # invalid | empty | error | dropped_length | kept | truncated
    full_tokens: int = 0  # rendered length after the length policy
    tokens: int = 0  # length after --max-length, as captured
    supervised: int = 0
    trainable: bool = False
    written: bool = False  # the row belongs to the new dataset
    row_bytes: int = 0
    line: Optional[str] = None
    error: Optional[str] = None


def loader_view(row: Any):
    """The conversation safe_conversations_generator hands to preprocessing."""

    if not isinstance(row, dict):
        raise TypeError("row is not a JSON object")
    key = "conversations" if "conversations" in row else "messages"
    raw_messages = row.get(key)
    if raw_messages is None:
        raw_messages = []
    if not isinstance(raw_messages, list):
        raise TypeError(f"{key!r} is not a list")
    conversation, positions = [], []
    for position, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            continue
        conversation.append(
            {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                for k, v in message.items()
            }
        )
        positions.append(position)
    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            tools = []
    if not isinstance(tools, list):
        tools = []
    return key, raw_messages, conversation, positions, tools


def render_loss_mask(stack, conversation, tools, train_only_last_turn):
    tokenizer, template, preprocess_conversations = stack
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processed = preprocess_conversations(
            tokenizer,
            [conversation],
            template,
            max_length=UNBOUNDED_LENGTH,
            train_only_last_turn=train_only_last_turn,
            tools=[tools],
        )
    if not processed["loss_mask"]:
        return None
    return processed["loss_mask"][0][0]


def last_fitting_assistant(stack, conversation, tools, train_only_last_turn, limit):
    """Largest assistant index whose conversation prefix renders within limit."""

    assistants = [
        index
        for index, message in enumerate(conversation)
        if message.get("role", message.get("from")) in ("assistant", "gpt")
    ]
    best = None
    low, high = 0, len(assistants) - 1
    while low <= high:  # prefix lengths grow with every message
        middle = (low + high) // 2
        end = assistants[middle]
        loss_mask = render_loss_mask(
            stack, conversation[: end + 1], tools, train_only_last_turn
        )
        if loss_mask is not None and len(loss_mask) <= limit:
            best = (end, loss_mask)
            low = middle + 1
        else:
            high = middle - 1
    return best


def analyze_row(
    stack,
    line: str,
    *,
    train_only_last_turn: bool,
    max_tokens: Optional[int],
    overlength: str,
    max_length: int,
    minimum_valid_tokens: Optional[int],
    keep_untrainable: bool,
    write_output: bool,
) -> RowResult:
    try:
        row = json.loads(line)
        key, raw_messages, conversation, positions, tools = loader_view(row)
    except (json.JSONDecodeError, TypeError) as exc:
        return RowResult("invalid", error=f"{type(exc).__name__}: {exc}")
    try:
        loss_mask = render_loss_mask(stack, conversation, tools, train_only_last_turn)
        if loss_mask is None:
            return RowResult("empty")
        status = "kept"
        if max_tokens is not None and len(loss_mask) > max_tokens:
            fitting = None
            if overlength == "truncate":
                fitting = last_fitting_assistant(
                    stack, conversation, tools, train_only_last_turn, max_tokens
                )
            if fitting is None:
                return RowResult("dropped_length", full_tokens=len(loss_mask))
            end, loss_mask = fitting
            row = dict(row)
            row[key] = raw_messages[: positions[end] + 1]
            status = "truncated"
    except Exception as exc:  # prepare would crash on this row
        return RowResult("error", error=f"{type(exc).__name__}: {exc}")

    captured = loss_mask[:max_length]
    supervised = int(captured.sum())
    trainable = has_consecutive_supervised_tokens(captured) and (
        minimum_valid_tokens is None or supervised >= minimum_valid_tokens
    )
    written = trainable or keep_untrainable
    text = None
    if written:
        text = line if status == "kept" else json.dumps(row, ensure_ascii=False)
    return RowResult(
        status,
        full_tokens=len(loss_mask),
        tokens=len(captured),
        supervised=supervised,
        trainable=trainable,
        written=written,
        row_bytes=len(text.encode("utf-8")) + 1 if text is not None else 0,
        line=text if write_output else None,
    )


def load_processing_stack(tokenizer_path: str, chat_template: str, trust_remote_code: bool):
    from specforge.data.preprocessing import preprocess_conversations
    from specforge.data.template import TEMPLATE_REGISTRY
    from specforge.utils import load_tokenizer

    if chat_template not in TEMPLATE_REGISTRY.get_all_template_names():
        raise ValueError(f"chat template {chat_template!r} is not registered")
    tokenizer = load_tokenizer(tokenizer_path, trust_remote_code=trust_remote_code)
    return tokenizer, TEMPLATE_REGISTRY.get(chat_template), preprocess_conversations


def _init_worker(tokenizer_path: str, chat_template: str, trust_remote_code: bool):
    global _WORKER_STACK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    _WORKER_STACK = load_processing_stack(tokenizer_path, chat_template, trust_remote_code)


def _analyze_in_worker(line: str, **options) -> RowResult:
    return analyze_row(_WORKER_STACK, line, **options)


@dataclass
class SourceResult:
    spec: SourceSpec
    output_path: Optional[str]
    counts: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    # One entry per row of the new dataset, in file order.
    tokens: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    full_tokens: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    supervised: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    trainable: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    dataset_bytes: int = 0


def _line_blocks(stream, progress) -> Iterator[List[str]]:
    block = []
    for line in stream:
        progress.update(len(line.encode("utf-8")))
        if line.strip():
            block.append(line.rstrip("\n"))
            if len(block) == LINES_PER_BLOCK:
                yield block
                block = []
    if block:
        yield block


def analyze_source(
    spec: SourceSpec,
    args: argparse.Namespace,
    *,
    output_path: Optional[str],
    stack=None,
    pool=None,
) -> SourceResult:
    options = dict(
        train_only_last_turn=spec.train_only_last_turn,
        max_tokens=spec.max_tokens,
        overlength=spec.overlength,
        max_length=args.max_length,
        minimum_valid_tokens=args.minimum_valid_tokens,
        keep_untrainable=args.keep_untrainable,
        write_output=output_path is not None,
    )
    analyze = (
        partial(_analyze_in_worker, **options)
        if pool is not None
        else partial(analyze_row, stack, **options)
    )
    result = SourceResult(spec, output_path)
    counts = {
        k: 0
        for k in ("rows", "invalid", "empty", "error", "dropped_length", "truncated", "untrainable", "samples", "cut_by_max_length")
    }
    tokens, full_tokens, supervised, trainable = [], [], [], []
    output = open(output_path, "x", encoding="utf-8") if output_path else nullcontext()
    with open(spec.path, encoding="utf-8") as source, output as sink, tqdm(
        total=os.path.getsize(spec.path),
        unit="B",
        unit_scale=True,
        desc=os.path.basename(spec.path),
    ) as progress:
        for block in _line_blocks(source, progress):
            rows = (
                pool.imap(analyze, block, chunksize=16)
                if pool is not None
                else map(analyze, block)
            )
            for row in rows:
                counts["rows"] += 1
                if row.status in ("invalid", "empty", "error", "dropped_length"):
                    counts[row.status] += 1
                    if row.error and len(result.errors) < ERROR_EXAMPLES:
                        result.errors.append(f"row {counts['rows']}: {row.error}")
                    continue
                counts["truncated"] += row.status == "truncated"
                if not row.trainable:
                    counts["untrainable"] += 1
                else:
                    counts["samples"] += 1
                    counts["cut_by_max_length"] += row.full_tokens > row.tokens
                if not row.written:
                    continue
                tokens.append(row.tokens)
                full_tokens.append(row.full_tokens)
                supervised.append(row.supervised)
                trainable.append(row.trainable)
                result.dataset_bytes += row.row_bytes
                if sink is not None:
                    sink.write(row.line + "\n")
    result.counts = counts
    result.tokens = np.asarray(tokens, dtype=np.int64)
    result.full_tokens = np.asarray(full_tokens, dtype=np.int64)
    result.supervised = np.asarray(supervised, dtype=np.int64)
    result.trainable = np.asarray(trainable, dtype=bool)
    return result


def captured_sample_lengths(
    results: Sequence[SourceResult], *, shuffle: bool, seed: int, num_samples: Optional[int]
) -> np.ndarray:
    """Sample lengths in the order prepare_hidden_states captures them.

    build_eagle3_dataset shuffles each file with ``seed`` before filtering, and
    mix_source_datasets shuffles the concatenation of several files once more;
    ``datasets`` draws both permutations from ``np.random.default_rng(seed)``.
    """

    parts = []
    for result in results:
        permutation = np.random.default_rng(seed).permutation(len(result.tokens))
        parts.append(result.tokens[permutation[result.trainable[permutation]]])
    if not parts:
        return np.zeros(0, np.int64)
    mixed = parts[0] if len(parts) == 1 else np.concatenate(parts)
    if len(parts) > 1 and shuffle:
        mixed = mixed[np.random.default_rng(seed).permutation(len(mixed))]
    if num_samples is not None:
        mixed = mixed[:num_samples]
    return mixed


def feature_storage(
    lengths: np.ndarray, layout: FeatureLayout, *, batch_size: int, dp_size: int
) -> Dict[str, int]:
    """Files and bytes the capture loop writes for samples of these lengths."""

    count = len(lengths)
    storage = {"files": 0, "tokens": 0, "bytes": 0, "dropped_by_drop_last": 0, "padding_tokens": 0}
    if count == 0:
        return storage
    per_rank = math.ceil(count / dp_size)
    # DistributedSampler(shuffle=False) repeats leading indices to even out ranks.
    indices = np.arange(per_rank * dp_size) % count
    for rank in range(dp_size):
        rank_lengths = lengths[indices[rank::dp_size]]
        full = len(rank_lengths) // batch_size * batch_size
        storage["dropped_by_drop_last"] += len(rank_lengths) - full
        if full == 0:
            continue
        batches = rank_lengths[:full].reshape(-1, batch_size)
        padded = int(batches.max(axis=1).sum()) * batch_size
        storage["files"] += full
        storage["tokens"] += padded
        storage["padding_tokens"] += padded - int(batches.sum())
    storage["bytes"] = (
        storage["files"] * layout.file_overhead_bytes
        + storage["tokens"] * layout.per_token_bytes
    )
    return storage


def _distribution(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {"total": 0, "mean": 0.0, "p50": 0, "p90": 0, "p99": 0, "max": 0}
    p50, p90, p99 = np.percentile(values, [50, 90, 99])
    return {
        "total": int(values.sum()),
        "mean": float(values.mean()),
        "p50": float(p50),
        "p90": float(p90),
        "p99": float(p99),
        "max": int(values.max()),
    }


def build_report(
    args: argparse.Namespace, results: Sequence[SourceResult], layout: FeatureLayout
) -> Dict[str, Any]:
    sources = []
    for result in results:
        mask = result.trainable
        storage = feature_storage(result.tokens[mask], layout, batch_size=1, dp_size=1)
        sources.append(
            {
                "path": os.path.abspath(result.spec.path),
                "train_only_last_turn": result.spec.train_only_last_turn,
                "max_tokens": result.spec.max_tokens,
                "overlength": result.spec.overlength,
                "output_path": result.output_path,
                **result.counts,
                "errors": result.errors,
                "tokens": _distribution(result.tokens[mask]),
                "supervised_tokens": _distribution(result.supervised[mask]),
                "feature_bytes_unbatched": storage["bytes"],
                "dataset_bytes": result.dataset_bytes,
            }
        )

    lengths = captured_sample_lengths(
        results,
        shuffle=not args.no_shuffle,
        seed=args.shuffle_seed,
        num_samples=args.num_samples,
    )
    storage = feature_storage(
        lengths, layout, batch_size=args.batch_size, dp_size=args.dp_size
    )
    all_tokens = np.concatenate([r.tokens[r.trainable] for r in results])
    all_supervised = np.concatenate([r.supervised[r.trainable] for r in results])
    # Offsets and three int64 columns of the tokenized cache, for every row the
    # map step sees (before the trainability filters).
    mapped_rows = sum(len(r.tokens) for r in results)
    mapped_tokens = sum(int(r.tokens.sum()) for r in results)
    tokenized_cache = mapped_tokens * 3 * TOKEN_ID_BYTES + mapped_rows * 48
    raw_cache = sum(r.dataset_bytes for r in results)
    with open(args.draft_model_config, encoding="utf-8") as stream:
        draft = json.load(stream)
    vocab = int(draft.get("vocab_size") or 0)
    draft_vocab = int(draft.get("draft_vocab_size") or vocab)
    vocab_mapping = draft_vocab * 8 + vocab + 4096
    return {
        "layout": {
            "hidden_states_width": layout.aux_width,
            "target_last_hidden_states_width": layout.hidden_size,
            "dtype": args.hidden_dtype,
            "bytes_per_token": layout.per_token_bytes,
            "bytes_per_file_overhead": layout.file_overhead_bytes,
        },
        "sources": sources,
        "total": {
            "samples_captured": storage["files"],
            "samples_before_num_samples_and_batching": int(len(all_tokens)),
            "tokens": _distribution(all_tokens),
            "supervised_tokens": _distribution(all_supervised),
            "supervised_ratio": (
                float(all_supervised.sum() / all_tokens.sum()) if all_tokens.sum() else 0.0
            ),
            "captured_tokens": storage["tokens"],
            "padding_tokens": storage["padding_tokens"],
            "dropped_by_drop_last": storage["dropped_by_drop_last"],
            "feature_bytes": storage["bytes"],
            "tokenized_cache_bytes": tokenized_cache,
            "raw_dataset_cache_bytes": raw_cache,
            "vocab_mapping_bytes": vocab_mapping,
            "disk_bytes": storage["bytes"] + tokenized_cache + raw_cache + vocab_mapping,
        },
    }


def _size(num_bytes: float) -> str:
    return f"{num_bytes / 1024**4:,.3f} TiB ({num_bytes / 1000**4:,.3f} TB, {num_bytes / 1024**3:,.1f} GiB)"


def print_report(report: Dict[str, Any], args: argparse.Namespace) -> None:
    layout = report["layout"]
    print(
        f"\nFeature file: input_ids/loss_mask int64, hidden_states "
        f"[1,T,{layout['hidden_states_width']}] and target_last_hidden_states "
        f"[1,T,{layout['target_last_hidden_states_width']}] in {layout['dtype']} -> "
        f"{layout['bytes_per_token']:,} bytes/token + {layout['bytes_per_file_overhead']:,} bytes/file"
    )
    for source in report["sources"]:
        mode = "last turn" if source["train_only_last_turn"] else "all turns"
        tokens, supervised = source["tokens"], source["supervised_tokens"]
        print(f"\n[{mode}] {source['path']}")
        print(
            f"  rows {source['rows']:,}: invalid {source['invalid']:,}, "
            f"no messages {source['empty']:,}, render errors {source['error']:,}"
        )
        limit = source["max_tokens"]
        print(
            f"  over {limit if limit is not None else '-'} tokens: dropped "
            f"{source['dropped_length']:,}, truncated {source['truncated']:,} "
            f"({source['overlength']})"
        )
        print(
            f"  untrainable after --max-length and filters: {source['untrainable']:,}; "
            f"samples: {source['samples']:,} ({source['cut_by_max_length']:,} cut by --max-length)"
        )
        print(
            f"  tokens/sample: mean {tokens['mean']:,.1f}, p50 {tokens['p50']:,.0f}, "
            f"p90 {tokens['p90']:,.0f}, p99 {tokens['p99']:,.0f}, max {tokens['max']:,}"
        )
        print(
            f"  supervised/sample: mean {supervised['mean']:,.1f}, p50 {supervised['p50']:,.0f}, "
            f"max {supervised['max']:,}; total {tokens['total']:,} tokens, "
            f"{supervised['total']:,} supervised"
        )
        print(f"  features (batch 1): {_size(source['feature_bytes_unbatched'])}")
        if source["output_path"]:
            print(f"  wrote {source['output_path']}")
        for error in source["errors"]:
            print(f"  ! {error}")
    total = report["total"]
    print("\n== Total")
    print(
        f"  samples captured: {total['samples_captured']:,} "
        f"(of {total['samples_before_num_samples_and_batching']:,} trainable; "
        f"batch {args.batch_size}, dp {args.dp_size}, "
        f"{total['dropped_by_drop_last']:,} lost to drop_last)"
    )
    print(
        f"  tokens/sample: mean {total['tokens']['mean']:,.1f}, p50 {total['tokens']['p50']:,.0f}, "
        f"p90 {total['tokens']['p90']:,.0f}, p99 {total['tokens']['p99']:,.0f}, max {total['tokens']['max']:,}"
    )
    print(
        f"  supervised/sample: mean {total['supervised_tokens']['mean']:,.1f} "
        f"({total['supervised_ratio']:.1%} of tokens)"
    )
    print(
        f"  captured tokens: {total['captured_tokens']:,} "
        f"(of which batch padding {total['padding_tokens']:,})"
    )
    print(f"  hidden-state features  : {_size(total['feature_bytes'])}")
    print(f"  tokenized dataset cache: {_size(total['tokenized_cache_bytes'])}")
    print(f"  raw dataset cache      : {_size(total['raw_dataset_cache_bytes'])}")
    print(f"  total disk             : {_size(total['disk_bytes'])}")
    if args.output_dir:
        data = [s["output_path"] for s in report["sources"] if not s["train_only_last_turn"]]
        last = [s["output_path"] for s in report["sources"] if s["train_only_last_turn"]]
        print("\nprepare_hidden_states.py data arguments for the new files:")
        if data:
            flag = "--data-path" + (" (with --train-only-last-turn)" if args.train_only_last_turn else "")
            print(f"  {flag} {' '.join(data)}")
        if last:
            print(f"  --last-turn-data-path {' '.join(last)}")


def plan_output_paths(sources: Sequence[SourceSpec], output_dir: Optional[str]):
    if output_dir is None:
        return [None] * len(sources)
    os.makedirs(output_dir, exist_ok=True)
    paths, seen = [], set()
    for spec in sources:
        name = Path(spec.path).name
        stem, suffix = os.path.splitext(name)
        candidate, index = name, 1
        while candidate in seen:
            candidate = f"{stem}-{index}{suffix}"
            index += 1
        seen.add(candidate)
        path = os.path.join(output_dir, candidate)
        if os.path.abspath(path) == os.path.abspath(spec.path):
            raise ValueError(f"--output-dir would overwrite the input {spec.path}")
        if os.path.exists(path):
            raise FileExistsError(f"refusing to overwrite {path}")
        paths.append(path)
    return paths


def run(args: argparse.Namespace, *, stack=None) -> Dict[str, Any]:
    for limit in (args.max_tokens, args.last_turn_max_tokens):
        if limit is not None and limit > args.max_length:
            print(
                f"WARNING: a length limit ({limit}) exceeds --max-length "
                f"({args.max_length}); prepare truncates those rows from the right."
            )
    layout = FeatureLayout.from_draft_config(
        args.draft_model_config,
        hidden_size=args.target_hidden_size,
        dtype_name=args.hidden_dtype,
    )
    sources = resolve_sources(args)
    for spec in sources:
        if not os.path.isfile(spec.path):
            raise FileNotFoundError(spec.path)
    output_paths = plan_output_paths(sources, args.output_dir)

    pool = None
    if stack is None and args.num_workers > 1:
        pool = multiprocessing.get_context().Pool(
            args.num_workers,
            initializer=_init_worker,
            initargs=(args.tokenizer_path, args.chat_template, args.trust_remote_code),
        )
    elif stack is None:
        warnings.filterwarnings("ignore")
        stack = load_processing_stack(
            args.tokenizer_path, args.chat_template, args.trust_remote_code
        )
    try:
        results = [
            analyze_source(spec, args, output_path=path, stack=stack, pool=pool)
            for spec, path in zip(sources, output_paths)
        ]
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    report = build_report(args, results, layout)
    print_report(report, args)
    if args.report_path:
        with open(args.report_path, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
