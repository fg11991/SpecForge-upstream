"""Generate offline draft-training features with local SGLang capture.

The local target exists only for this preprocessing command. Online training
consumes features from an external server and never loads a target model in the
trainer process. Precomputing target features removes the target model's memory
and latency cost from the later offline training run. ``--strategy`` selects
the algorithm-owned capture layers and persisted tensor schema.
The hidden states are saved in ${output_path} and the vocabulary mapping is saved
in ${output_path}/vocab_mapping/vocab_mapping.pt
which is used for the offline training.

Usage:
torchrun --nproc_per_node=2 \
    scripts/prepare_hidden_states.py \
    --target-model-path Qwen/Qwen3-8B \
    --data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-path ./cache/hidden_states/sharegpt_qwen3-8b \
    --chat-template qwen \
    --max-length 4096 \
    --tp-size 1 \
    --batch-size 32 \
    --num-samples 10000 \
    --strategy dspark \
    --draft-model-config configs/qwen3-8b-dspark.json


Several files can go into one feature directory. Each is tokenized on its own:
--data-path files are supervised on every assistant turn (on the last one only
with --train-only-last-turn), --last-turn-data-path files on the last assistant
turn only. --preformat-data-path and --preformat-last-turn-data-path apply
the same supervision choices to JSONL files containing rendered text. The
samples are then interleaved with --shuffle-seed (or kept in source group
order with --no-shuffle), and ${output_path}/dataset_manifest.json
records the mix so a resumed run cannot silently reuse features of another one:
torchrun --nproc_per_node=8 \
    scripts/prepare_hidden_states.py \
    --target-model-path deepseek-ai/DeepSeek-V4-Flash-DSpark \
    --data-path ./cache/dataset/cot.jsonl ./cache/dataset/nocot.jsonl \
    --last-turn-data-path ./cache/dataset/agent_traces.jsonl \
    --output-path ./cache/hidden_states/dsv4-mix \
    --chat-template deepseek-v4 \
    --max-length 32768 \
    --tp-size 8 \
    --batch-size 8 \
    --strategy dspark \
    --draft-model-config configs/deepseek-v4-flash-dspark.json

To add a new dataset to a feature directory whose old features are partly kept
(continued training), delete the old features you no longer want, declare the
index ranges you kept, and point --output-path at the same directory. The new
samples fill the indices outside those ranges, gaps first; anything on disk
outside them is reported as a conflict before the target is touched:
    ... --output-path ./cache/hidden_states/dsv4-mix \
    --data-path ./cache/dataset/new.jsonl \
    --reserved-index-ranges 0-200000,300000-400000

For pre-formatted data (with chat template already applied), add --is-preformatted:
torchrun --nproc_per_node=2 \
    scripts/prepare_hidden_states.py \
    --target-model-path Qwen/Qwen3-8B \
    --data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-path ./cache/hidden_states/sharegpt_qwen3-8b \
    --chat-template qwen \
    --max-length 4096 \
    --tp-size 1 \
    --batch-size 32 \
    --num-samples 10000 \
    --strategy dspark \
    --draft-model-config configs/qwen3-8b-dspark.json \
    --is-preformatted
"""

import argparse
import gc
import gzip
import hashlib
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from datasets import Dataset, concatenate_datasets
from tqdm import tqdm
from transformers import AutoConfig

from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.application import resolve_offline_capture
from specforge.config import Config
from specforge.data.preprocessing import (
    build_eagle3_dataset,
    generate_vocab_mapping_file,
)
from specforge.data.utils import prepare_dp_dataloaders
from specforge.distributed import (
    destroy_distributed,
    get_dp_group,
    get_tp_group,
    init_distributed,
    is_tp_rank_0,
)
from specforge.offline_capture import OfflineSGLangCapture, load_offline_capture
from specforge.offline_capture.reserved_indices import (
    IndexMap,
    ReservedIndexConflict,
    parse_index_ranges,
    plan_reserved_capture,
)
from specforge.utils import (
    get_local_device,
    is_xpu,
    load_tokenizer,
    print_args_with_dots,
    print_with_rank,
    rank_0_priority,
    safe_conversations_generator,
)


@dataclass(frozen=True)
class OfflineCapturePlan:
    """Resolved algorithm-owned feature schema for one preparation run."""

    strategy: str
    draft_config: object
    capture_method: str
    capture_layers: tuple[int, ...]
    layout: OfflineCaptureLayout
    loss_mask_filter: Optional[Callable[[object], bool]]


def parse_args():
    parser = argparse.ArgumentParser()

    # model-related arguments
    model_group = parser.add_argument_group("model")
    model_group.add_argument("--target-model-path", type=str, required=True)
    model_group.add_argument(
        "--strategy",
        type=str,
        default="eagle3",
        help="Offline draft strategy (default: eagle3)",
    )
    model_group.add_argument(
        "--draft-model-config",
        type=str,
        default=None,
        help=(
            "Draft config used to resolve capture layers; required by strategies "
            "without target-derived defaults"
        ),
    )
    model_group.add_argument(
        "--vocab-mapping-path",
        type=str,
        default=None,
        help=(
            "Reuse an existing vocab_mapping.pt after validating its t2d/d2t "
            "shapes. This skips mapping generation and permits bounded smoke "
            "candidates for a pruned draft vocabulary. The validated file is "
            "copied to <output-path>/vocab_mapping/vocab_mapping.pt so training "
            "on these features does not derive a mapping of its own."
        ),
    )
    model_group.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading models",
    )
    data_group = parser.add_argument_group("data")
    data_group.add_argument(
        "--data-path",
        type=str,
        nargs="+",
        default=[],
        help=(
            "Conversation JSONL file(s) supervised on every assistant turn "
            "(on the last one only with --train-only-last-turn)."
        ),
    )
    data_group.add_argument(
        "--last-turn-data-path",
        type=str,
        nargs="+",
        default=[],
        help=(
            "Conversation JSONL file(s) supervised on the last assistant turn "
            "only, e.g. agent trajectories whose earlier turns were written by "
            "another model."
        ),
    )
    data_group.add_argument(
        "--preformat-data-path",
        "--preformat-datapath",
        nargs="+",
        default=[],
        metavar="FILE",
        help="JSONL file(s) with rendered text. Supervise every assistant turn "
        "(only the last with --train-only-last-turn).",
    )
    data_group.add_argument(
        "--preformat-last-turn-data-path",
        "--preformat-lastturndatapath",
        nargs="+",
        default=[],
        metavar="FILE",
        help="JSONL file(s) with rendered text. Supervise only the last assistant turn.",
    )
    data_group.add_argument(
        "--train-only-last-turn",
        action="store_true",
        help="Supervise only the last assistant turn of --data-path and --preformat-data-path too.",
    )
    data_group.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Seed for shuffling each file and for interleaving the files.",
    )
    data_group.add_argument(
        "--no-shuffle",
        action="store_true",
        help=(
            "Concatenate the files in command-line order instead of "
            "interleaving them. Each file is still shuffled on its own."
        ),
    )
    data_group.add_argument(
        "--print-samples",
        action="store_true",
        help=(
            f"On rank 0, print the first {PRINTED_SAMPLES_PER_SOURCE} processed "
            "samples of every data file -- the rendered conversation with its "
            "supervised tokens marked, and its loss mask -- right after that "
            "file is tokenized and filtered."
        ),
    )
    data_group.add_argument("--max-length", type=int, default=2048)
    data_group.add_argument("--chat-template", type=str, default="llama3")
    data_group.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override the chat template's history reasoning policy. For Qwen3.8, "
            "--no-preserve-thinking removes reasoning before the latest real user "
            "query, retaining the current query's tool-chain reasoning. "
            "Omit to keep the tokenizer default."
        ),
    )
    data_group.add_argument(
        "--is-preformatted",
        action="store_true",
        help="Read --data-path and --last-turn-data-path as already rendered text.",
    )
    data_group.add_argument("--num-samples", type=int, default=None)
    data_group.add_argument(
        "--filter-candidate-samples",
        type=int,
        default=None,
        help=(
            "Optional smoke-test bound for strategies with an algorithm loss-mask "
            "filter. After the normal deterministic shuffle, tokenize only this "
            "many candidates, then filter and take --num-samples. Omit for full "
            "corpus semantics. Must be >= --num-samples when both are set."
        ),
    )
    data_group.add_argument("--build-dataset-num-proc", type=int, default=8)
    data_group.add_argument(
        "--skip-vocab-mapping",
        "--no-vocab-mapping",
        action="store_true",
        help=(
            "Skip loss-token counting and vocab_mapping.pt generation. Hidden "
            "states are still prepared normally."
        ),
    )
    data_group.add_argument(
        "--minimum-valid-tokens",
        type=int,
        default=None,
        help=(
            "Drop samples whose loss mask holds fewer trainable tokens after "
            "truncation, so prompt-only rows never reach the capture. This "
            "counts tokens anywhere in the mask; DSpark additionally needs two "
            "adjacent ones, which scripts/filter_trainable_conversations.py "
            "checks on the source JSONL."
        ),
    )

    inference_group = parser.add_argument_group("inference")
    inference_group.add_argument("--tp-size", type=int, default=1)
    inference_group.add_argument(
        "--target-backend",
        choices=("sglang", "hf", "vllm"),
        default="sglang",
        help=(
            "Engine that runs the target. 'hf' runs the Transformers reference "
            "model in one process across every visible accelerator (launch "
            "with one process per node); it exists for targets with no local "
            "serving engine, currently Qwen3.8-Flash-Next (qwen4_exp). 'vllm' "
            "asks a running vLLM / vLLM-Ascend server started with the "
            "extract_hidden_states method and ExampleHiddenStatesConnector."
        ),
    )
    inference_group.add_argument(
        "--hf-num-devices",
        type=int,
        default=None,
        help="Accelerators the 'hf' backend spreads the layers over (default: all visible).",
    )
    inference_group.add_argument(
        "--hf-attn-implementation",
        choices=("sdpa", "eager"),
        default="sdpa",
        help="Transformers attention implementation for the 'hf' backend.",
    )
    inference_group.add_argument(
        "--vllm-url",
        default="http://127.0.0.1:9811",
        help="Base URL of the 'vllm' backend's server.",
    )
    inference_group.add_argument(
        "--vllm-served-model-name",
        default=None,
        help="The server's --served-model-name (default: --target-model-path).",
    )
    inference_group.add_argument(
        "--vllm-concurrency",
        type=int,
        default=4,
        help=(
            "Requests in flight for the 'vllm' backend; keep it at or below the "
            "server's --max-num-seqs and use it as --batch-size."
        ),
    )
    inference_group.add_argument(
        "--vllm-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait for one 'vllm' capture request.",
    )
    inference_group.add_argument(
        "--vllm-path-map",
        default=None,
        help=(
            "SERVER_PREFIX=LOCAL_PREFIX when the server writes its capture files "
            "under a path this process sees elsewhere (another container)."
        ),
    )
    inference_group.add_argument(
        "--vllm-keep-captures",
        action="store_true",
        help="Keep the server's capture files after converting them (debugging).",
    )
    inference_group.add_argument("--batch-size", type=int, default=32)

    others_group = parser.add_argument_group("others")
    others_group.add_argument("--cache-dir", type=str, default="./cache")
    others_group.add_argument("--output-path", type=str, default=None)
    others_group.add_argument(
        "--dist-timeout",
        type=int,
        default=2000,
        help="Timeout for collective communication in minutes, default to 2000 so that it does not go timeout",
    )
    others_group.add_argument(
        "--num-io-threads",
        type=int,
        default=None,
        help="Number of threads for async I/O operations (default: all of CPU cores).",
    )
    others_group.add_argument(
        "--num-workers", type=int, default=4, help="Number of workers for DataLoader"
    )
    others_group.add_argument(
        "--io-queue-size",
        type=int,
        default=50,
        help="Max number of pending I/O futures.",
    )
    others_group.add_argument(
        "--file-group-size",
        type=int,
        default=2000,
        help="Number of files per subdirectory.",
    )
    others_group.add_argument(
        "--reserved-index-ranges",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Index ranges of features already in --output-path that are kept, "
            "e.g. 0-200000,300000-400000 (half-open like the rows_* directory "
            "names: 0-200000 is data_0..data_199999). The new dataset goes to "
            "the other indices in order, gaps first. Every other feature file "
            "in the directory is a conflict reported before capture."
        ),
    )
    others_group.add_argument(
        "--compress",
        action="store_true",
        help="Compress hidden state files on disk (gzip).",
    )
    others_group.add_argument(
        "--compression-level",
        type=int,
        default=6,
        help="Gzip compression level (1-9).",
    )

    sglang_group = parser.add_argument_group("sglang")
    sglang_group.add_argument(
        "--sglang-attention-backend",
        default="flashinfer",
        help="Attention backend used by the offline SGLang capture",
    )
    sglang_group.add_argument("--sglang-mem-fraction-static", type=float, default=0.4)
    sglang_group.add_argument(
        "--sglang-max-total-tokens",
        type=int,
        default=None,
        help=(
            "KV pool ceiling in tokens (default: one capture batch). Hybrid "
            "sliding-window targets have this raised automatically so the SWA "
            "sub-pool alone can hold a batch. SGLang caps the pool at the "
            "profiled capacity either way."
        ),
    )
    sglang_group.add_argument("--sglang-context-length", type=int, default=None)
    sglang_group.add_argument(
        "--sglang-quantization",
        default=None,
        help=(
            "SGLang quantization method for the capture target (e.g. "
            "'modelslim' for Ascend W8A8 checkpoints, 'compressed-tensors'). "
            "Required when the checkpoint carries no quantization_config and "
            "SGLang would otherwise have to guess the compute path."
        ),
    )
    sglang_group.add_argument("--sglang-enable-nccl-nvls", action="store_true")
    sglang_group.add_argument("--sglang-enable-symm-mem", action="store_true")
    sglang_group.add_argument("--sglang-enable-torch-compile", action="store_true")
    sglang_group.add_argument("--sglang-enable-dp-attention", action="store_true")
    sglang_group.add_argument("--sglang-enable-dp-lm-head", action="store_true")
    sglang_group.add_argument("--sglang-ep-size", type=int, default=1)
    sglang_group.add_argument(
        "--sglang-disable-radix-cache",
        action="store_true",
        help=(
            "Disable the SGLang radix (prefix) cache (default: enabled). "
            "Required for hybrid linear-attention/Mamba targets on ROCm, whose "
            "mamba radix-cache extra_buffer strategy asserts CUDA/MUSA/NPU "
            "(FLA) at server init."
        ),
    )
    args = parser.parse_args()
    sources = resolve_data_sources(args)
    if not sources:
        parser.error(
            "pass at least one data source (--data-path, --last-turn-data-path, "
            "--preformat-data-path or --preformat-last-turn-data-path)"
        )
    resolved = [os.path.abspath(source.path) for source in sources]
    if len(set(resolved)) != len(resolved):
        parser.error("each data file may be passed only once")
    if args.reserved_index_ranges is not None:
        try:
            args.reserved_index_ranges = parse_index_ranges(args.reserved_index_ranges)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.skip_vocab_mapping and args.vocab_mapping_path is None:
            parser.error(
                "--reserved-index-ranges would build vocab_mapping.pt from the new "
                "dataset alone; pass --skip-vocab-mapping (and build it over the "
                "whole directory with scripts/build_vocab_mapping.py) or reuse one "
                "with --vocab-mapping-path"
            )
    return args


def _resolve_draft_vocab_size(draft_config: object) -> int:
    """Read the vocabulary size from the canonical resolved draft config."""

    missing = object()
    value = getattr(draft_config, "draft_vocab_size", missing)
    if value is missing:
        value = getattr(draft_config, "vocab_size", None)

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            "resolved draft model config must define a positive "
            f"draft_vocab_size (or vocab_size fallback), got {value!r}"
        )
    return value


@dataclass(frozen=True)
class DataSource:
    """One conversation file and how its assistant turns are supervised."""

    path: str
    train_only_last_turn: bool
    is_preformatted: bool = False


# Parser behaviour the CLI cannot express. Bump a template's entry whenever its
# rendering or loss mask changes, so processed-dataset caches written by the
# old code are never reused.
_RENDERER_VERSIONS = {
    "deepseek-v4": "vllm-encoder-v2",
    "qwen3.8-trace": "verbatim-system-v1",
}

DATASET_MANIFEST_NAME = "dataset_manifest.json"
PRINTED_SAMPLES_PER_SOURCE = 5
LOSS_OPEN, LOSS_CLOSE = "<<LOSS>>", "<</LOSS>>"


def resolve_data_sources(args: argparse.Namespace) -> List[DataSource]:
    groups = (
        (args.data_path, args.train_only_last_turn, args.is_preformatted),
        (args.last_turn_data_path, True, args.is_preformatted),
        (args.preformat_data_path, args.train_only_last_turn, True),
        (args.preformat_last_turn_data_path, True, True),
    )
    return [
        DataSource(path, last_turn, preformatted)
        for paths, last_turn, preformatted in groups
        for path in paths
    ]


def _source_cache_key(args: argparse.Namespace, source: DataSource) -> str:
    try:
        stat = os.stat(source.path)
        file_identity = [stat.st_size, stat.st_mtime_ns]
    except FileNotFoundError:
        file_identity = None
    identity = {
        "path": os.path.abspath(source.path),
        "file": file_identity,
        "train_only_last_turn": source.train_only_last_turn,
        "max_length": args.max_length,
        "chat_template": args.chat_template,
        "renderer": _RENDERER_VERSIONS.get(args.chat_template),
        "target_model_path": args.target_model_path,
        "is_preformatted": source.is_preformatted,
        "filter_candidate_samples": args.filter_candidate_samples,
        "shuffle_seed": args.shuffle_seed,
    }
    if args.preserve_thinking is not None:
        identity["preserve_thinking"] = args.preserve_thinking
    return hashlib.md5(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def load_source_dataset(args: argparse.Namespace, source: DataSource) -> Dataset:
    path = source.path
    stat = os.stat(path)
    return Dataset.from_generator(
        generator=safe_conversations_generator,
        # A string, not a list: from_generator shards list-valued kwargs
        # across its num_proc workers.
        gen_kwargs={
            "file_path": path,
            "file_identity": f"{stat.st_size}-{stat.st_mtime_ns}",
            "is_preformatted": source.is_preformatted,
        },
        cache_dir=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "cache",
            "hf_dataset",
        ),
        num_proc=min(args.build_dataset_num_proc, 32),
    )


def build_processed_dataset(
    args: argparse.Namespace,
    dataset,
    tokenizer,
    *,
    source: DataSource,
    loss_mask_filter: Optional[Callable[[object], bool]] = None,
):
    """Tokenize one complete, un-sharded source once on rank 0."""

    with rank_0_priority():
        print_with_rank(
            f"Main process is building the dataset cache for {source.path}..."
        )
        return build_eagle3_dataset(
            dataset=dataset,
            tokenizer=tokenizer,
            chat_template=args.chat_template,
            max_length=args.max_length,
            shuffle_seed=args.shuffle_seed,
            cache_dir=os.path.join(args.cache_dir, "processed_dataset"),
            cache_key=_source_cache_key(args, source),
            is_preformatted=source.is_preformatted,
            train_only_last_turn=source.train_only_last_turn,
            preserve_thinking=args.preserve_thinking,
            num_proc=args.build_dataset_num_proc,
            minimum_valid_tokens=args.minimum_valid_tokens,
            loss_mask_filter=loss_mask_filter,
            candidate_samples=(
                args.filter_candidate_samples if loss_mask_filter is not None else None
            ),
        )


def mix_source_datasets(datasets, *, shuffle: bool, seed: int):
    """Join processed sources into one deterministic sample order.

    Every rank computes the same order, so the DP split and the on-disk sample
    indices agree. A lone source is returned as is: it was already shuffled
    with the same seed while it was built.
    """

    if len(datasets) == 1:
        return datasets[0]
    mixed = concatenate_datasets(list(datasets))
    if shuffle:
        mixed = mixed.shuffle(seed=seed)
    mixed.set_format(type="torch")
    return mixed


def summarize_source(source: DataSource, *, rows: int, dataset) -> Dict[str, object]:
    tokens = supervised_tokens = 0
    for batch in dataset.iter(batch_size=1024):
        for loss_mask in batch["loss_mask"]:
            loss_mask = torch.as_tensor(loss_mask)
            tokens += int(loss_mask.numel())
            supervised_tokens += int(loss_mask.sum())
    return {
        "path": os.path.abspath(source.path),
        "train_only_last_turn": source.train_only_last_turn,
        "is_preformatted": source.is_preformatted,
        "rows": rows,
        "samples": len(dataset),
        "tokens": tokens,
        "supervised_tokens": supervised_tokens,
    }


def build_dataset_manifest(
    args: argparse.Namespace,
    source_stats: List[Dict[str, object]],
    *,
    total_samples: int,
) -> Dict[str, object]:
    """Describe everything that decides which sample lands at which index."""

    formats = {stats["is_preformatted"] for stats in source_stats}
    common_format = next(iter(formats)) if len(formats) == 1 else None
    if common_format is not None:
        # Keep the exact v1 identity for existing captures, including reserved-index resumes.
        source_stats = [
            {key: value for key, value in stats.items() if key != "is_preformatted"}
            for stats in source_stats
        ]
    manifest = {
        "version": 1,
        "target_model_path": args.target_model_path,
        "chat_template": args.chat_template,
        "renderer": _RENDERER_VERSIONS.get(args.chat_template),
        "max_length": args.max_length,
        "is_preformatted": common_format,
        "minimum_valid_tokens": args.minimum_valid_tokens,
        "filter_candidate_samples": args.filter_candidate_samples,
        "num_samples": args.num_samples,
        "shuffle": not args.no_shuffle,
        "shuffle_seed": args.shuffle_seed,
        "sources": source_stats,
        "total_samples": total_samples,
    }
    if args.preserve_thinking is not None:
        manifest["preserve_thinking"] = args.preserve_thinking
    return manifest


def print_dataset_mix(manifest: Mapping[str, object]) -> None:
    order = (
        f"interleaved with seed {manifest['shuffle_seed']}"
        if manifest["shuffle"]
        else "concatenated in order"
    )
    print(f"Dataset mix ({order}):")
    for stats in manifest["sources"]:
        mode = "last turn" if stats["train_only_last_turn"] else "all turns"
        print(
            f"  [{mode}] {stats['path']}: {stats['rows']} rows -> "
            f"{stats['samples']} samples, {stats['supervised_tokens']}/"
            f"{stats['tokens']} supervised tokens"
        )
    print(f"  total: {manifest['total_samples']} samples")


def supervised_spans(loss_mask: Sequence[int]) -> List[Tuple[int, int]]:
    """Half-open token ranges whose loss mask is 1."""

    spans, start = [], None
    for index, value in enumerate(loss_mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(loss_mask)))
    return spans


def format_processed_sample(tokenizer, input_ids, loss_mask) -> str:
    """Render one processed sample the way the capture will consume it."""

    ids = torch.as_tensor(input_ids).reshape(-1).tolist()
    mask = torch.as_tensor(loss_mask).reshape(-1).tolist()
    spans = supervised_spans(mask)

    def decode(token_ids):
        return tokenizer.decode(token_ids, skip_special_tokens=False)

    marked, cursor = [], 0
    for start, end in spans:
        marked.append(decode(ids[cursor:start]))
        marked.append(LOSS_OPEN + decode(ids[start:end]) + LOSS_CLOSE)
        cursor = end
    marked.append(decode(ids[cursor:]))

    runs = []
    for value in mask:
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    return "\n".join(
        [
            f"tokens: {len(ids)}, supervised tokens: {sum(mask)}, "
            f"supervised spans [start, end): {spans}",
            f"--- conversation (loss_mask=1 inside {LOSS_OPEN} ... {LOSS_CLOSE}) ---",
            "".join(marked),
            "--- loss_mask (value x run length) ---",
            " ".join(f"{value}x{length}" for value, length in runs),
        ]
    )


def print_processed_samples(tokenizer, source: DataSource, dataset) -> None:
    mode = "last turn" if source.train_only_last_turn else "all turns"
    count = min(PRINTED_SAMPLES_PER_SOURCE, len(dataset))
    if count == 0:
        print(f"===== [{mode}] {source.path}: no samples survived processing =====")
    for index in range(count):
        row = dataset[index]
        print(
            f"\n===== [{mode}] {source.path}: processed sample {index + 1}/{count} ====="
        )
        print(format_processed_sample(tokenizer, row["input_ids"], row["loss_mask"]))


def write_dataset_manifest(output_path: str, manifest: Mapping[str, object]) -> str:
    """Record the dataset a feature directory holds, or refuse a different one.

    Feature files are named by sample index and existing ones are skipped, so
    resuming into a directory built from another mix would silently pair old
    features with new indices.
    """

    manifest_path = os.path.join(output_path, DATASET_MANIFEST_NAME)
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as stream:
            existing = json.load(stream)
        if existing != manifest:
            changed = sorted(
                key
                for key in set(existing) | set(manifest)
                if existing.get(key) != manifest.get(key)
            )
            raise ValueError(
                f"{manifest_path} describes a different dataset (differs in: "
                f"{', '.join(changed)}); its features would be reused by index. "
                "Use a fresh --output-path."
            )
        return manifest_path
    if os.path.isdir(output_path) and any(
        name.startswith("rows_") for name in os.listdir(output_path)
    ):
        raise ValueError(
            f"{output_path} already holds features without a "
            f"{DATASET_MANIFEST_NAME}, so its dataset cannot be verified. "
            "Use a fresh --output-path."
        )
    os.makedirs(output_path, exist_ok=True)
    temporary_path = f"{manifest_path}.{uuid.uuid4().hex}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    os.replace(temporary_path, manifest_path)
    return manifest_path


def _publish_dataset_manifest(
    output_path: str, manifest: Optional[Mapping[str, object]]
) -> None:
    """Check and write the manifest on global rank 0; fail every rank alike."""

    result = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = {"path": write_dataset_manifest(output_path, manifest)}
        except BaseException as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
    dist.broadcast_object_list(result, src=0)
    if result[0] is None or "error" in result[0]:
        reason = "rank 0 did not publish a result"
        if result[0] is not None:
            reason = result[0]["error"]
        raise RuntimeError(f"failed to publish the dataset manifest: {reason}")


def write_reserved_dataset_manifest(
    output_path: str,
    manifest: Mapping[str, object],
    reserved,
    file_group_size: int,
) -> Tuple[str, List[Tuple[int, int]], List[str]]:
    """Place a new dataset beside kept features and record it.

    The manifest of the directory's previous run is kept inside the new one,
    so the directory's history stays readable after any number of additions.
    """

    manifest_path = os.path.join(output_path, DATASET_MANIFEST_NAME)
    existing = None
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as stream:
            existing = json.load(stream)
    plan = plan_reserved_capture(
        output_path=output_path,
        reserved=reserved,
        base_manifest=manifest,
        existing_manifest=existing,
        file_group_size=file_group_size,
    )
    report = list(plan.report)
    if plan.resumed:
        report.insert(0, "resuming the same incremental capture")
    else:
        os.makedirs(output_path, exist_ok=True)
        temporary_path = f"{manifest_path}.{uuid.uuid4().hex}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as stream:
            json.dump(plan.manifest, stream, indent=2, ensure_ascii=False)
        os.replace(temporary_path, manifest_path)
    return manifest_path, plan.assigned, report


def _publish_reserved_dataset_manifest(
    args: argparse.Namespace, manifest: Optional[Mapping[str, object]]
) -> IndexMap:
    """Plan on global rank 0, then give every rank the same index map."""

    result = [None]
    if dist.get_rank() == 0:
        try:
            path, assigned, report = write_reserved_dataset_manifest(
                args.output_path,
                manifest,
                args.reserved_index_ranges,
                args.file_group_size,
            )
            print(f"Incremental capture into {args.output_path} ({path}):")
            for line in report:
                print(f"  {line}")
            result[0] = {"assigned": assigned}
        except ReservedIndexConflict as exc:
            result[0] = {"error": str(exc)}
        except BaseException as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
    dist.broadcast_object_list(result, src=0)
    if result[0] is None or "error" in result[0]:
        reason = "rank 0 did not publish a result"
        if result[0] is not None:
            reason = result[0]["error"]
        raise RuntimeError(f"incremental capture refused: {reason}")
    return IndexMap(result[0]["assigned"])


def _generate_shared_vocab_mapping(
    dataset,
    *,
    output_path: str,
    target_vocab_size: int,
    draft_vocab_size: int,
) -> str:
    """Generate one mapping on global rank 0 and propagate failures to peers."""

    mapping_dir = os.path.join(output_path, "vocab_mapping")
    mapping_path = os.path.join(mapping_dir, "vocab_mapping.pt")
    result = [None]
    if dist.get_rank() == 0:
        temporary_path = None
        try:
            temporary_key = f".vocab_mapping.{uuid.uuid4().hex}"
            temporary_path = generate_vocab_mapping_file(
                dataset=dataset,
                target_vocab_size=target_vocab_size,
                draft_vocab_size=draft_vocab_size,
                cache_dir=mapping_dir,
                cache_key=temporary_key,
            )
            mapping = torch.load(
                temporary_path,
                map_location="cpu",
                weights_only=True,
            )
            d2t = mapping.get("d2t")
            t2d = mapping.get("t2d")
            if not isinstance(d2t, torch.Tensor) or tuple(d2t.shape) != (
                draft_vocab_size,
            ):
                raise ValueError(
                    f"{temporary_path} has invalid d2t shape; expected "
                    f"({draft_vocab_size},), got {getattr(d2t, 'shape', None)}"
                )
            if not isinstance(t2d, torch.Tensor) or tuple(t2d.shape) != (
                target_vocab_size,
            ):
                raise ValueError(
                    f"{temporary_path} has invalid t2d shape; expected "
                    f"({target_vocab_size},), got {getattr(t2d, 'shape', None)}"
                )
            os.replace(temporary_path, mapping_path)
            temporary_path = None
            result[0] = {"path": mapping_path}
        except BaseException as exc:
            result[0] = {
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if temporary_path is not None:
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass

    dist.broadcast_object_list(result, src=0)
    if result[0] is None or "error" in result[0]:
        reason = "rank 0 did not publish a result"
        if result[0] is not None:
            reason = result[0]["error"]
        raise RuntimeError(f"failed to generate vocabulary mapping: {reason}")
    if result[0]["path"] != mapping_path:
        raise RuntimeError(
            "vocabulary mapping generator returned an unexpected path: "
            f"{result[0]['path']} != {mapping_path}"
        )
    return mapping_path


def _validate_bounded_vocab_mapping(
    *,
    candidate_samples: Optional[int],
    draft_vocab_size: int,
    target_vocab_size: int,
    vocab_mapping_path: Optional[str] = None,
) -> None:
    if (
        candidate_samples is not None
        and draft_vocab_size < target_vocab_size
        and vocab_mapping_path is None
    ):
        raise ValueError(
            "--filter-candidate-samples cannot generate a pruned vocabulary "
            "mapping: a bounded smoke candidate set produces unstable t2d/d2t "
            "that could be mistaken for the full-corpus mapping. Omit the flag, "
            "or pass --vocab-mapping-path to reuse a validated full-corpus "
            "mapping."
        )


def _reuse_shared_vocab_mapping(
    mapping_path: str,
    *,
    output_path: str,
    target_vocab_size: int,
    draft_vocab_size: int,
) -> str:
    """Validate an existing mapping on rank zero and publish it with the run.

    The validated file is copied under ``output_path`` so a reused mapping ends
    up exactly where a generated one would. Without that copy the feature
    directory carries no mapping, and a training run that does not set
    ``model.vocab_mapping_path`` derives a fresh one from these features --
    which for a bounded smoke capture is the unstable mapping this flag exists
    to avoid.
    """

    mapping_dir = os.path.join(output_path, "vocab_mapping")
    published_path = os.path.join(mapping_dir, "vocab_mapping.pt")
    result = [None]
    if dist.get_rank() == 0:
        temporary_path = None
        try:
            resolved_path = os.path.abspath(os.path.expanduser(mapping_path))
            mapping = torch.load(
                resolved_path,
                map_location="cpu",
                weights_only=True,
            )
            if not isinstance(mapping, Mapping):
                raise ValueError("mapping payload must be a mapping")
            d2t = mapping.get("d2t")
            t2d = mapping.get("t2d")
            if not isinstance(d2t, torch.Tensor) or tuple(d2t.shape) != (
                draft_vocab_size,
            ):
                raise ValueError(
                    f"invalid d2t shape; expected ({draft_vocab_size},), "
                    f"got {getattr(d2t, 'shape', None)}"
                )
            if not isinstance(t2d, torch.Tensor) or tuple(t2d.shape) != (
                target_vocab_size,
            ):
                raise ValueError(
                    f"invalid t2d shape; expected ({target_vocab_size},), "
                    f"got {getattr(t2d, 'shape', None)}"
                )
            os.makedirs(mapping_dir, exist_ok=True)
            already_published = os.path.exists(published_path) and os.path.samefile(
                resolved_path, published_path
            )
            if not already_published:
                # Copy the bytes rather than re-serializing the two validated
                # tensors: the published file then matches the source exactly,
                # including any extra keys a future mapping format adds.
                temporary_path = os.path.join(
                    mapping_dir, f".vocab_mapping.{uuid.uuid4().hex}.tmp"
                )
                shutil.copyfile(resolved_path, temporary_path)
                os.replace(temporary_path, published_path)
                temporary_path = None
            result[0] = {"path": published_path}
        except BaseException as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if temporary_path is not None:
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass

    dist.broadcast_object_list(result, src=0)
    if result[0] is None or "error" in result[0]:
        reason = "rank 0 did not publish a result"
        if result[0] is not None:
            reason = result[0]["error"]
        raise RuntimeError(f"failed to reuse vocabulary mapping: {reason}")
    if result[0]["path"] != published_path:
        raise RuntimeError(
            "vocabulary mapping reuse returned an unexpected path: "
            f"{result[0]['path']} != {published_path}"
        )
    return published_path


def _prepare_shared_vocab_mapping(
    dataset,
    *,
    output_path: str,
    existing_mapping_path: Optional[str],
    target_vocab_size: int,
    draft_vocab_size: int,
) -> str:
    if existing_mapping_path is not None:
        return _reuse_shared_vocab_mapping(
            existing_mapping_path,
            output_path=output_path,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    return _generate_shared_vocab_mapping(
        dataset,
        output_path=output_path,
        target_vocab_size=target_vocab_size,
        draft_vocab_size=draft_vocab_size,
    )


def _sglang_kwargs(args: argparse.Namespace) -> Dict[str, object]:
    return {
        "attention_backend": args.sglang_attention_backend,
        "mem_fraction_static": args.sglang_mem_fraction_static,
        "context_length": args.sglang_context_length,
        "quantization": getattr(args, "sglang_quantization", None),
        "enable_nccl_nvls": args.sglang_enable_nccl_nvls,
        "enable_symm_mem": args.sglang_enable_symm_mem,
        "enable_torch_compile": args.sglang_enable_torch_compile,
        "enable_dp_attention": args.sglang_enable_dp_attention,
        "enable_dp_lm_head": args.sglang_enable_dp_lm_head,
        "ep_size": args.sglang_ep_size,
        "disable_radix_cache": getattr(args, "sglang_disable_radix_cache", False),
        "max_running_requests": args.batch_size,
        "max_total_tokens": (
            getattr(args, "sglang_max_total_tokens", None)
            or args.batch_size * args.max_length
        ),
    }


def resolve_offline_capture_plan(
    args: argparse.Namespace,
    target_config: AutoConfig,
) -> OfflineCapturePlan:
    """Resolve capture layers and output keys through the algorithm registry."""

    strategy = getattr(args, "strategy", "eagle3")
    model = {
        "target_model_path": args.target_model_path,
        "draft_model_config": getattr(args, "draft_model_config", None),
        "trust_remote_code": args.trust_remote_code,
        "cache_dir": getattr(args, "cache_dir", None),
    }
    cfg = Config(
        model=model,
        data={
            "hidden_states_path": args.output_path or "__offline_capture__",
            "max_length": args.max_length,
        },
        training={"strategy": strategy},
    )
    resolved = resolve_offline_capture(cfg, target_config=target_config)
    return OfflineCapturePlan(
        strategy=resolved.run.algorithm.name,
        draft_config=resolved.draft_config,
        capture_method=resolved.capture_method,
        capture_layers=resolved.capture_layers,
        layout=resolved.layout,
        loss_mask_filter=resolved.loss_mask_filter,
    )


def build_target_model(
    args: argparse.Namespace,
    model_config: AutoConfig,
    capture_layers: List[int],
    capture_method: str = "eagle3",
) -> OfflineSGLangCapture:
    """Build the local target used only by this preprocessing command."""
    target_backend = getattr(args, "target_backend", "sglang")
    if target_backend == "hf":
        backend_kwargs = {
            "backend": "hf",
            "num_devices": getattr(args, "hf_num_devices", None),
            "attn_implementation": getattr(args, "hf_attn_implementation", "sdpa"),
        }
    elif target_backend == "vllm":
        backend_kwargs = {
            "backend": "vllm",
            "url": args.vllm_url,
            "served_model_name": args.vllm_served_model_name,
            "concurrency": args.vllm_concurrency,
            "timeout": args.vllm_timeout,
            "keep_captures": args.vllm_keep_captures,
            "path_map": args.vllm_path_map,
        }
    else:
        backend_kwargs = _sglang_kwargs(args)
    target_model = load_offline_capture(
        args.target_model_path,
        torch_dtype=(
            model_config.dtype
            if hasattr(model_config, "dtype")
            else model_config.torch_dtype
        ),
        trust_remote_code=args.trust_remote_code,
        **backend_kwargs,
    )
    target_model.set_capture_layers(
        capture_layers,
        capture_method=capture_method,
    )
    return target_model


class HiddenStatesGenerator:
    """
    This is a generator for creating and saving the hidden states based on the target model.
    It includes the following features:
        1. Fixes a potential deadlock in TP > 1 scenarios when a batch is skipped.
        2. Implements a context manager (`with` statement) for robust resource handling.
        3. Makes internal settings (like queue sizes, group sizes) configurable.
        4. Centralizes resource cleanup logic.
    """

    def __init__(
        self,
        target_model,
        capture_layout: Optional[OfflineCaptureLayout] = None,
        num_io_threads: int = 4,
        io_queue_size: int = 50,
        file_group_size: int = 2000,
        compress: bool = False,
        compression_level: int = 6,
    ):
        """
        Args:
            target_model: The model for inference.
            capture_layout: Algorithm-owned mapping from captured states to files.
            num_io_threads: Number of threads for async I/O.
            io_queue_size: Max number of pending I/O futures before cleanup.
            file_group_size: Number of files per subdirectory.
        """
        self.model = target_model
        self.capture_layout = capture_layout or OfflineCaptureLayout(
            capture_method="eagle3",
            aux_feature="aux_hidden_state",
            last_hidden_feature="hidden_state",
            passthrough=(
                ("input_ids", "input_ids"),
                ("loss_mask", "loss_mask"),
            ),
        )

        # --- Configurable parameters ---
        self.num_io_threads = num_io_threads
        self.io_queue_size = io_queue_size
        self.file_group_size = file_group_size
        self.compress = compress
        self.compression_level = compression_level
        self.file_extension = ".ckpt.gz" if self.compress else ".ckpt"

        # progress bar should only shown on TP rank = 0
        self.show_progress = dist.get_rank(get_tp_group()) == 0

        # --- REFACTOR: Thread pool is now managed by __enter__ and __exit__ ---
        self.io_executor = None
        self.pending_futures = []

    def __enter__(self):
        """Initializes resources when entering a 'with' block."""
        if is_tp_rank_0():
            self.io_executor = ThreadPoolExecutor(max_workers=self.num_io_threads)
        self.pending_futures = []
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Cleans up resources when exiting a 'with' block."""
        if is_tp_rank_0() and self.io_executor is not None:
            if self.show_progress:
                print("\nWaiting for all async I/O operations to complete...")
            self._wait_all_saves()
            self.io_executor.shutdown(wait=True)
            self.io_executor = None  # Reset for safety

        # Final barrier to ensure all processes exit generate() cleanly
        dist.barrier()

    def _save_tensor_sync(
        self,
        record: Mapping[str, torch.Tensor],
        output_file: str,
    ) -> None:
        """
        Save a feature record synchronously, skipping records containing NaNs.

        Args:
            record: The algorithm-specific feature record to save.
            output_file (str): The path to the output file.
        """
        persisted = dict(record)
        for feature_name, tensor in persisted.items():
            if not torch.is_tensor(tensor):
                raise TypeError(
                    f"offline feature {feature_name!r} must be a tensor, got "
                    f"{type(tensor).__name__}"
                )
            if (torch.is_floating_point(tensor) or torch.is_complex(tensor)) and bool(
                torch.isnan(tensor).any()
            ):
                print(
                    f"Warning: NaN found in {feature_name} for {output_file}. "
                    "Skipping save."
                )
                return

        temporary = f"{output_file}.{uuid.uuid4().hex}.tmp"
        try:
            if self.compress:
                with gzip.open(
                    temporary, "wb", compresslevel=self.compression_level
                ) as f:
                    torch.save(persisted, f)
            else:
                torch.save(persisted, temporary)
            # Publish only a fully closed stream. Interrupted jobs may leave a
            # .tmp file, but the training reader never lists that suffix.
            os.replace(temporary, output_file)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def _save_tensor_async(
        self,
        record: Mapping[str, torch.Tensor],
        output_file: str,
    ) -> None:
        """
        Submit a job to the io_executor to save the data point asynchronously.

        Args:
            record: The algorithm-specific feature record to save.
            output_file (str): The path to the output file.
        """
        assert is_tp_rank_0(), "Only tp_rank=0 should call _save_tensor_async"
        # If the queue of pending save operations is full, we must wait.
        if len(self.pending_futures) >= self.io_queue_size:
            # First, try to clear any futures that have already finished without waiting.
            self.pending_futures = [f for f in self.pending_futures if not f.done()]
            # If the queue is *still* full, it means all I/O threads are busy and we have
            # a backlog. We must now block the main generation loop and wait for the
            # oldest I/O operation to complete before proceeding.
            if len(self.pending_futures) >= self.io_queue_size:
                self.pending_futures.pop(0).result()

        future = self.io_executor.submit(self._save_tensor_sync, record, output_file)
        self.pending_futures.append(future)

    def _wait_all_saves(self):
        """
        This method is to ensure that all submitted jobs are completed.
        """
        if is_tp_rank_0() and self.pending_futures:
            for future in tqdm(
                self.pending_futures,
                desc="Finalizing Writes",
                disable=not self.show_progress,
            ):
                future.result()  # Wait and raise exception if any
            self.pending_futures.clear()

    def _prepare_output_dirs(
        self,
        output_path: str,
        start_idx: int,
        total_samples: int,
        index_map: Optional[IndexMap] = None,
    ) -> None:
        """
        The dataset is organized into groups of files, each group has a folder which contains the files for this group. For example, if the
        file_group_size is 2000, the 0-1999 samples will be saved in the folder "rows_0-2000", the 2000-3999 samples will be saved in the folder "rows_2000-4000", etc.

        Args:
            output_path (str): The path to the output directory.
            start_idx (int): The starting index of the samples to save.
            total_samples (int): The total number of samples to save.

        Returns:
            None
        """
        if not is_tp_rank_0() or total_samples == 0:
            return
        if index_map is None:
            spans = [(start_idx, start_idx + total_samples)]
        else:
            spans = index_map.spans(start_idx, start_idx + total_samples)
        for first, stop in spans:
            start_group = (first // self.file_group_size) * self.file_group_size
            end_group = ((stop - 1) // self.file_group_size) * self.file_group_size
            for group_start_idx in range(
                start_group, end_group + 1, self.file_group_size
            ):
                grouped_subdir = (
                    f"rows_{group_start_idx}-{group_start_idx + self.file_group_size}"
                )
                output_dir = os.path.join(output_path, grouped_subdir)
                os.makedirs(output_dir, exist_ok=True)

    def _check_existing_files_batch(
        self, output_path: str, global_indices: List[int]
    ) -> List[bool]:
        """
        A helper function to check if the files for the given global indices exist.

        Args:
            output_path (str): The path to the output directory.
            global_indices (List[int]): The global indices of the samples to check.

        Returns:
            List[bool]: A list of booleans indicating if the files for the given global indices exist.
        """
        if not is_tp_rank_0():
            return [False] * len(global_indices)

        def check_single_file(idx):
            def is_nonempty_file(path):
                try:
                    return os.path.isfile(path) and os.path.getsize(path) > 0
                except OSError:
                    return False

            if is_nonempty_file(self._get_file_path(output_path, idx)):
                return True
            uncompressed_ckpt = self._get_file_path(output_path, idx, extension=".ckpt")
            compressed_ckpt = self._get_file_path(
                output_path, idx, extension=".ckpt.gz"
            )
            return is_nonempty_file(uncompressed_ckpt) or is_nonempty_file(
                compressed_ckpt
            )

        # Parallel file existence check
        with ThreadPoolExecutor(max_workers=self.num_io_threads) as executor:
            exists = list(executor.map(check_single_file, global_indices))
        return exists

    def _get_file_path(
        self, output_path: str, idx: int, extension: Optional[str] = None
    ) -> str:
        """
        A helper function to get the standard file path for the data point with the given index.

        Args:
            output_path (str): The path to the output directory.
            idx (int): The global index of the data point.

        Returns:
            str: The file path for the data point.
        """
        ext = self.file_extension if extension is None else extension
        group_idx = (idx // self.file_group_size) * self.file_group_size
        grouped_subdir = f"rows_{group_idx}-{group_idx + self.file_group_size}"
        return os.path.join(output_path, grouped_subdir, f"data_{idx}{ext}")

    @torch.no_grad()
    def generate(
        self,
        data_loader: torch.utils.data.DataLoader,
        output_path: str,
        start_idx: int = 0,
        samples_per_dp: int = 0,
        index_map: Optional[IndexMap] = None,
    ):
        """
        This version prioritizes minimal CPU RAM usage above all else, even at the cost of performance.
        - It processes samples one-by-one within the tp_rank_0 process.
        - It avoids batching GPU-to-CPU transfers.
        - It ensures only one sample's data is in RAM for I/O at any given time.
        """
        self._prepare_output_dirs(output_path, start_idx, samples_per_dp, index_map)

        tp_group = get_tp_group()
        tp_group_ranks = dist.get_process_group_ranks(tp_group)
        tp_rank_0_global = tp_group_ranks[0]
        global_idx = start_idx
        device = get_local_device()

        progress_bar = tqdm(
            data_loader,
            disable=(not self.show_progress),
            desc="Generating Hidden States",
            position=dist.get_rank(get_dp_group()),
            leave=True,
        )

        total_skipped, total_processed = 0, 0

        for batch_idx, batch in enumerate(progress_bar):
            batch_size = batch["input_ids"].size(0)
            # DistributedSampler pads every rank to the same length by
            # repeating samples; positions past this rank's share are those
            # repeats, which would land on another rank's (or no) index.
            in_share = [
                position < start_idx + samples_per_dp
                for position in range(global_idx, global_idx + batch_size)
            ]
            current_batch_indices = [
                index_map(position) if index_map is not None and keep else position
                for position, keep in zip(
                    range(global_idx, global_idx + batch_size), in_share
                )
            ]

            # # Step 1: Synchronize valid indices across TP group
            # we check which files already exist and sync this info across TP ranks
            # if exists, we will skip these samples
            if is_tp_rank_0():
                exists_list = self._check_existing_files_batch(
                    output_path, current_batch_indices
                )
                exists_tensor = torch.tensor(
                    exists_list, dtype=torch.bool, device=device
                )
            else:
                exists_tensor = torch.tensor(
                    [False] * batch_size, dtype=torch.bool, device=device
                )
            dist.broadcast(exists_tensor, src=tp_rank_0_global, group=tp_group)

            # Step 1: TP rank 0 checks which samples need processing
            valid_indices_in_batch = [
                i
                for i, exists in enumerate(exists_tensor)
                if not exists and in_share[i]
            ]
            sample_global_indices = [
                current_batch_indices[i] for i in valid_indices_in_batch
            ]
            num_valid = len(valid_indices_in_batch)
            total_skipped += batch_size - num_valid

            # Step 2: Filter batch before moving to GPU to save memory
            global_idx += batch_size
            filtered_batch = {
                "input_ids": batch["input_ids"][valid_indices_in_batch],
                "attention_mask": batch["attention_mask"][valid_indices_in_batch],
                "loss_mask": batch["loss_mask"][valid_indices_in_batch],
            }
            del batch
            if num_valid == 0:
                # Data has already been generated, no sample processing, update progress bar.
                if self.show_progress:
                    progress_bar.set_postfix(
                        {
                            "processed": total_processed,
                            "skipped": total_skipped,
                            "pending_io": (
                                len(self.pending_futures) if is_tp_rank_0() else 0
                            ),
                        }
                    )
                continue

            filtered_batch_gpu = {
                k: v.to(device, non_blocking=True) for k, v in filtered_batch.items()
            }
            captured = self.model.capture(
                **filtered_batch_gpu,
            )
            aux_hidden_states_list = captured.hidden_states
            last_hidden_states_list = captured.last_hidden_states
            if aux_hidden_states_list is None:
                aux_hidden_states_list = [None] * num_valid
            if last_hidden_states_list is None:
                last_hidden_states_list = [None] * num_valid

            del filtered_batch_gpu

            if is_tp_rank_0():
                for i, (
                    current_global_idx,
                    aux_hidden_states,
                    last_hidden_states,
                ) in enumerate(
                    zip(
                        sample_global_indices,
                        aux_hidden_states_list,
                        last_hidden_states_list,
                    )
                ):

                    row_input_ids = filtered_batch["input_ids"][i]
                    row_loss_mask = filtered_batch["loss_mask"][i]
                    if getattr(self.model, "unpadded_rows", False):
                        # The backend captured only the real tokens: save the
                        # record at that length, not the batch's padded one.
                        length = int(filtered_batch["attention_mask"][i].sum())
                        row_input_ids = row_input_ids[:length]
                        row_loss_mask = row_loss_mask[:length]
                        if aux_hidden_states is not None:
                            aux_hidden_states = aux_hidden_states[:length]
                        if last_hidden_states is not None:
                            last_hidden_states = last_hidden_states[:length]

                    # Process ONE sample at a time to minimize CPU RAM footprint
                    # 1. Transfer only the required slice for one sample to CPU
                    aux_hidden_states = (
                        aux_hidden_states.cpu().clone().unsqueeze(0)
                        if aux_hidden_states is not None
                        else None
                    )
                    last_hidden_states = (
                        last_hidden_states.cpu().clone().unsqueeze(0)
                        if last_hidden_states is not None
                        else None
                    )
                    record = self.capture_layout.materialize(
                        {
                            "input_ids": row_input_ids.clone(),
                            "loss_mask": row_loss_mask.clone(),
                            "aux_hidden_states": aux_hidden_states,
                            "last_hidden_states": last_hidden_states,
                        }
                    )

                    # 3. Save asynchronously (the backpressure logic is still crucial)
                    output_file = self._get_file_path(output_path, current_global_idx)
                    self._save_tensor_async(record, output_file)

                    # 4. Immediately clean up the single-sample CPU tensors
                    del last_hidden_states, aux_hidden_states

                total_processed += len(sample_global_indices)

            # Clean up the large GPU and CPU batch data
            del aux_hidden_states_list, last_hidden_states_list, filtered_batch

            if batch_idx % 5 == 0:  # Make GC and cache clearing more frequent
                accelerator = getattr(torch, device.type, None)
                if hasattr(accelerator, "empty_cache"):
                    accelerator.empty_cache()
                gc.collect()

            if self.show_progress:
                progress_bar.set_postfix(
                    {
                        "processed": total_processed,
                        "skipped": total_skipped,
                        "pending_io": (
                            len(self.pending_futures) if is_tp_rank_0() else 0
                        ),
                    }
                )

        if self.show_progress:
            print(
                f"\nGeneration loop finished. Processed: {total_processed}, Skipped: {total_skipped}"
            )
        dist.barrier()


def main():
    args = parse_args()
    if is_xpu():
        args.sglang_attention_backend = "triton"
    if args.num_io_threads is None:
        cpu_cores = os.cpu_count() or 1
        args.num_io_threads = max(1, cpu_cores)
    if args.output_path is None:
        args.output_path = os.path.join(
            Path(__file__).parent.parent, "cache", "hidden_states"
        )

    target_model_config = AutoConfig.from_pretrained(
        args.target_model_path,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
    )
    capture_plan = resolve_offline_capture_plan(args, target_model_config)
    draft_vocab_size = _resolve_draft_vocab_size(capture_plan.draft_config)
    if args.filter_candidate_samples is not None:
        if capture_plan.loss_mask_filter is None:
            raise ValueError(
                "--filter-candidate-samples is only valid for a strategy with "
                "an algorithm loss-mask filter"
            )
        if args.num_samples is None:
            raise ValueError(
                "--filter-candidate-samples requires --num-samples so the "
                "post-filter sample target is explicit"
            )
        if args.filter_candidate_samples < args.num_samples:
            raise ValueError("--filter-candidate-samples must be >= --num-samples")

    if args.target_backend == "hf" and args.tp_size != 1:
        raise ValueError(
            "--target-backend hf runs the whole target in one process; use "
            "--tp-size 1 and one process per node"
        )
    if args.target_backend == "vllm" and args.tp_size != 1:
        raise ValueError(
            "--target-backend vllm only sends requests; the server owns the "
            "parallelism, so use --tp-size 1"
        )
    # Initialize distributed environment (TP + DP)
    init_distributed(timeout=args.dist_timeout, tp_size=args.tp_size)
    print_args_with_dots(args)
    if dist.get_rank() == 0:
        print("Resolved draft model config:")
        print(capture_plan.draft_config.to_json_string(use_diff=False))
    print_with_rank(
        f"Resolved {capture_plan.strategy} offline "
        f"capture method {capture_plan.capture_method!r}, layers: "
        f"{list(capture_plan.capture_layers)}"
    )

    # Build target model (with TP)
    target_model = build_target_model(
        args,
        target_model_config,
        capture_layers=list(capture_plan.capture_layers),
        capture_method=capture_plan.capture_method,
    )
    target_text_config = getattr(
        target_model_config, "text_config", target_model_config
    )
    target_vocab_size = int(target_text_config.vocab_size)
    if draft_vocab_size > target_vocab_size:
        raise ValueError(
            f"draft_vocab_size={draft_vocab_size} exceeds target "
            f"vocab_size={target_vocab_size}"
        )
    _validate_bounded_vocab_mapping(
        candidate_samples=args.filter_candidate_samples,
        draft_vocab_size=draft_vocab_size,
        target_vocab_size=target_vocab_size,
        vocab_mapping_path=args.vocab_mapping_path,
    )

    print_with_rank(
        f"DP Rank {dist.get_rank(get_dp_group())}, TP Rank {dist.get_rank(get_tp_group())}, "
        f"DP Size {dist.get_world_size(get_dp_group())}, TP Size {dist.get_world_size(get_tp_group())}"
    )

    # Tokenize every source with its own loss-mask mode, then mix them
    sources = resolve_data_sources(args)
    for source in sources:
        if not os.path.exists(source.path):
            raise FileNotFoundError(f"Dataset path {source.path} does not exist")
    tokenizer = load_tokenizer(
        args.target_model_path, trust_remote_code=args.trust_remote_code
    )
    built_sources = []
    for source in sources:
        with rank_0_priority():
            print_with_rank(f"Loading/building dataset cache for {source.path}...")
            raw_dataset = load_source_dataset(args, source)
        processed = build_processed_dataset(
            args,
            raw_dataset,
            tokenizer,
            source=source,
            loss_mask_filter=capture_plan.loss_mask_filter,
        )
        if args.print_samples and dist.get_rank() == 0:
            print_processed_samples(tokenizer, source, processed)
        built_sources.append((source, len(raw_dataset), processed))
    eagle3_dataset = mix_source_datasets(
        [processed for _, _, processed in built_sources],
        shuffle=not args.no_shuffle,
        seed=args.shuffle_seed,
    )
    # --num-samples caps the mixed dataset, so every source keeps its share.
    if args.num_samples is not None:
        if (
            args.filter_candidate_samples is not None
            and len(eagle3_dataset) < args.num_samples
        ):
            raise ValueError(
                f"only {len(eagle3_dataset)} samples satisfy "
                f"{capture_plan.strategy} training eligibility in the "
                f"{args.filter_candidate_samples} shuffled candidates per file; "
                f"requested --num-samples={args.num_samples}"
            )
        eagle3_dataset = eagle3_dataset.select(
            range(min(args.num_samples, len(eagle3_dataset)))
        )
    if not len(eagle3_dataset):
        raise ValueError(
            f"no samples satisfy {capture_plan.strategy} training eligibility"
        )
    print_with_rank(f"Dataset prepared with {len(eagle3_dataset)} samples.")

    manifest = None
    if dist.get_rank() == 0:
        manifest = build_dataset_manifest(
            args,
            [
                summarize_source(source, rows=rows, dataset=processed)
                for source, rows, processed in built_sources
            ],
            total_samples=len(eagle3_dataset),
        )
        print_dataset_mix(manifest)
    index_map = None
    if args.reserved_index_ranges is None:
        _publish_dataset_manifest(args.output_path, manifest)
    else:
        index_map = _publish_reserved_dataset_manifest(args, manifest)

    if args.skip_vocab_mapping:
        if dist.get_rank() == 0:
            print("Skipping vocabulary mapping generation.")
    else:
        vocab_mapping_path = _prepare_shared_vocab_mapping(
            eagle3_dataset,
            output_path=args.output_path,
            existing_mapping_path=args.vocab_mapping_path,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
        if dist.get_rank() == 0:
            print(f"Vocabulary mapping ready at {vocab_mapping_path}")

    # Create DP-sharded dataloader
    data_loader = prepare_dp_dataloaders(
        dataset=eagle3_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        process_group=get_dp_group(),
    )

    print_with_rank(
        f"DataLoader created for DP Rank {dist.get_rank(get_dp_group())}. "
        f"Number of batches: {len(data_loader)}"
    )

    # Calculate starting index and sample count for current DP rank
    total = len(eagle3_dataset)
    dp_rank = dist.get_rank(get_dp_group())
    dp_size = dist.get_world_size(get_dp_group())

    # Calculate samples per DP rank (handle non-divisible case)
    samples_per_dp = total // dp_size
    remainder = total % dp_size

    # Earlier ranks handle one extra sample if there's a remainder
    if dp_rank < remainder:
        samples_per_dp += 1
        start_idx = dp_rank * samples_per_dp
    else:
        start_idx = dp_rank * samples_per_dp + remainder

    print_with_rank(
        f"DP Rank {dp_rank} will process {samples_per_dp} samples, "
        f"starting from index {start_idx}"
    )

    # Generate hidden states
    try:
        # Pass configurable arguments from args if needed
        with HiddenStatesGenerator(
            target_model,
            capture_layout=capture_plan.layout,
            num_io_threads=args.num_io_threads,
            io_queue_size=args.io_queue_size,
            file_group_size=args.file_group_size,
            compress=args.compress,
            compression_level=args.compression_level,
            # Other params like io_queue_size can also be added to argparse
        ) as hidden_states_generator:

            # Generate hidden states
            hidden_states_generator.generate(
                data_loader,
                output_path=args.output_path,
                start_idx=start_idx,
                samples_per_dp=samples_per_dp,
                index_map=index_map,
            )

    finally:
        # The finally block ensures destroy_distributed is always called
        print_with_rank("All hidden states generated or job finished.")
        destroy_distributed()


if __name__ == "__main__":
    main()
