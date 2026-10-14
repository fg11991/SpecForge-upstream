#!/usr/bin/env python3
"""How often is a DSpark training label the target's own greedy choice?

Reads offline DSpark features
(``input_ids`` / ``loss_mask`` / ``target_last_hidden_states``) and the target's
``lm_head``, and for every supervised label compares it with
``argmax(lm_head(target_last_hidden_states[t - 1]))`` -- the same teacher
training uses. Data regenerated greedily from this target should agree almost
everywhere; numerical near-ties alone cost a percent or two. A domain or a
position range that agrees much less was not written by this target's greedy
decode (non-lossless speculative decoding at regeneration time, different
weights, a template mismatch), and the drafter is being taught tokens the
target will never verify.

Results are split by sample type (CoT = some assistant turn has non-empty
reasoning, else NoCoT), by region (reasoning before ``</think>``, content after
it), and by the label's offset inside its assistant turn, which is the
generation position an eval run sees. Per-sample length, multi-turn share,
anchor coverage and a repetition-loop flag are reported alongside.

Records are read and pre-processed in DataLoader worker processes; the main
process only runs the lm_head on the device and accumulates vectorized counts.

  python scripts/diagnose_label_agreement.py \\
      --features /path/to/hidden_states --target /path/to/Qwen3.8-27B \\
      --num-samples 2000 --workers 16 --output agreement.json
"""

import argparse
import gzip
import io
import json
import os
import random

import numpy as np
import torch
from safetensors import safe_open
from tqdm import tqdm
from transformers import AutoTokenizer

BUCKETS = (0, 512, 1024, 2048, 4096, 8192, 16384, 32768)
BUCKET_NAMES = [f"{lo}-{hi}" for lo, hi in zip(BUCKETS, BUCKETS[1:])] + [
    f"{BUCKETS[-1]}+"
]
KINDS = ("cot", "nocot")
REGIONS = ("reasoning", "content")
STAT_KEYS = (
    "sequence_tokens",
    "supervised_tokens",
    "reasoning_tokens",
    "content_tokens",
    "turns",
    "anchor_coverage",
    "loop_fraction",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--features", required=True, help="prepare_hidden output dir")
    parser.add_argument("--target", required=True, help="target model dir (lm_head, tokenizer)")
    parser.add_argument("--lm-head-key", default="lm_head.weight")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument(
        "--positions-per-sample",
        type=int,
        default=1024,
        help="random supervised labels scored per sample (0 = all)",
    )
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--loop-ngram", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=512, help="labels per lm_head matmul")
    parser.add_argument("--workers", type=int, default=8, help="record loader processes")
    parser.add_argument(
        "--prefetch",
        type=int,
        default=2,
        help="records queued per worker; each holds ~10 MiB of hidden rows in /dev/shm",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--examples", type=int, default=20, help="mismatches to print")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None, help="write the summary as JSON")
    return parser.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return torch.device("npu")
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_lm_head(target, key):
    index_path = os.path.join(target, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            shard = json.load(f)["weight_map"][key]
    else:
        shard = "model.safetensors"
    with safe_open(os.path.join(target, shard), "pt") as f:
        return f.get_tensor(key)


def load_record(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return torch.load(io.BytesIO(f.read()), weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def list_records(features):
    paths = []
    walk = tqdm(os.walk(features), desc="listing", unit="dir", dynamic_ncols=True)
    for root, _, files in walk:
        walk.set_postfix(records=len(paths), refresh=False)
        for name in files:
            if name.startswith("data_") and name.endswith((".ckpt", ".ckpt.gz")):
                paths.append(os.path.join(root, name))
    return sorted(paths)


def supervised_runs(mask):
    """Contiguous supervised spans, i.e. one per assistant turn."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def loop_fraction(ids, n):
    """Share of positions whose n-gram already occurred earlier in ``ids``."""
    if len(ids) <= n:
        return 0.0
    raw = np.ascontiguousarray(ids, dtype=np.int64)
    width = n * raw.itemsize
    data = raw.tobytes()
    seen, repeated = set(), 0
    for i in range(len(raw) - n + 1):
        gram = data[i * raw.itemsize : i * raw.itemsize + width]
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / (len(raw) - n + 1)


class RecordDataset(torch.utils.data.Dataset):
    """Loads one record and prepares everything except the lm_head matmul."""

    def __init__(self, paths, args, think_end):
        self.paths = paths
        self.args = args
        self.think_end = think_end
        self.tokenizer = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.args.target, trust_remote_code=True
            )
        raw = load_record(path)
        ids = raw["input_ids"].reshape(-1).numpy().astype(np.int64)
        mask = (raw["loss_mask"].reshape(-1) > 0.5).numpy()
        last = raw["target_last_hidden_states"]
        last = last.reshape(-1, last.shape[-1])
        if last.shape[0] != len(ids):
            return {"path": path, "skip": f"{last.shape[0]} states for {len(ids)} ids"}

        runs = supervised_runs(mask)
        positions, regions, offsets, reasoning_parts = [], [], [], []
        is_cot = False
        reasoning_len = content_len = 0
        for start, end in runs:
            turn = ids[start:end]
            hits = np.flatnonzero(turn == self.think_end)
            split = int(hits[0]) if len(hits) else len(turn)
            # A leading slice is enough to tell real reasoning from the "\n" an
            # empty <think></think> shell leaves before </think>.
            if self.tokenizer.decode(turn[: min(split, 16)].tolist()).strip():
                is_cot = True
            reasoning_parts.append(turn[:split])
            reasoning_len += split
            content_len += len(turn) - split
            offset = np.arange(len(turn))
            positions.append(start + offset)
            regions.append((offset > split).astype(np.int64))
            offsets.append(offset)
        if not runs:
            return {"path": path, "skip": "no supervised tokens"}
        positions = np.concatenate(positions)
        regions = np.concatenate(regions)
        offsets = np.concatenate(offsets)
        keep = positions > 0
        positions, regions, offsets = positions[keep], regions[keep], offsets[keep]
        if len(positions) == 0:
            return {"path": path, "skip": "no scorable labels"}

        rng = np.random.default_rng((self.args.seed, index))
        limit = self.args.positions_per_sample
        if limit and len(positions) > limit:
            pick = np.sort(rng.choice(len(positions), limit, replace=False))
            positions, regions, offsets = positions[pick], regions[pick], offsets[pick]

        hidden = last[torch.from_numpy(positions - 1)].contiguous()
        bf16 = hidden.dtype == torch.bfloat16
        valid = int((mask[:-1] & mask[1:]).sum())
        stats = {
            "sequence_tokens": len(ids),
            "supervised_tokens": int(mask.sum()),
            "reasoning_tokens": reasoning_len,
            "content_tokens": content_len,
            "turns": len(runs),
            "anchor_coverage": min(self.args.num_anchors, valid) / max(valid, 1),
            "loop_fraction": loop_fraction(
                np.concatenate(reasoning_parts), self.args.loop_ngram
            ),
        }
        return {
            "path": path,
            "kind": 0 if is_cot else 1,
            "ids": ids,
            "positions": positions,
            "regions": regions,
            "buckets": np.searchsorted(BUCKETS, offsets, side="right") - 1,
            "offsets": offsets,
            "labels": ids[positions],
            # As plain numpy bytes: a torch tensor would travel through
            # torch.multiprocessing shared memory, whose handles keep each
            # worker alive for DataLoader's 5 s join timeout at shutdown.
            "hidden": hidden.view(torch.int16).numpy() if bf16 else hidden.numpy(),
            "hidden_bf16": bf16,
            "stats": stats,
        }


def identity(item):
    return item


def describe(values):
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": pick(0.5),
        "p90": pick(0.9),
        "max": values[-1],
    }


def main():
    args = parse_args()
    random.seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    think_end = tokenizer.convert_tokens_to_ids("</think>")

    paths = list_records(args.features)
    if not paths:
        raise SystemExit(f"no data_*.ckpt under {args.features}")
    if args.num_samples and len(paths) > args.num_samples:
        paths = random.sample(paths, args.num_samples)
    workers = min(args.workers, len(paths))
    cores = os.cpu_count() or 1
    if workers > cores:
        print(f"warning: {workers} workers on {cores} cores; extra workers only add overhead")
    print(f"scoring {len(paths)} records with {workers} loader workers")

    loader = torch.utils.data.DataLoader(
        RecordDataset(paths, args, think_end),
        batch_size=None,
        num_workers=workers,
        collate_fn=identity,
        prefetch_factor=args.prefetch if workers > 0 else None,
    )
    # Fork the loader workers before the device runtime comes up.
    records = iter(loader)

    device = pick_device(args.device)
    lm_head = load_lm_head(args.target, args.lm_head_key).to(device)
    print(f"device={device} lm_head={tuple(lm_head.shape)} {lm_head.dtype}")

    shape = (len(KINDS), len(REGIONS), len(BUCKET_NAMES))
    count = np.zeros(shape, dtype=np.int64)
    agree_sum = np.zeros(shape, dtype=np.int64)
    top_sum = np.zeros(shape)
    label_sum = np.zeros(shape)
    sample_stats = {kind: {key: [] for key in STAT_KEYS + ("sample_agreement",)} for kind in KINDS}
    examples, mismatches = [], 0

    with torch.inference_mode():
        progress = tqdm(records, total=len(paths), desc="scoring", unit="rec", dynamic_ncols=True)
        for done, item in enumerate(progress, 1):
            if "skip" in item:
                progress.write(f"skip {item['path']}: {item['skip']}")
                continue
            hidden = torch.from_numpy(item["hidden"])
            if item["hidden_bf16"]:
                hidden = hidden.view(torch.bfloat16)
            hidden = hidden.to(device=device, dtype=lm_head.dtype)
            labels = torch.from_numpy(item["labels"]).to(device)
            tops, top_ids, label_ps = [], [], []
            for lo in range(0, len(labels), args.chunk):
                probs = torch.softmax(
                    torch.nn.functional.linear(hidden[lo : lo + args.chunk], lm_head).float(),
                    dim=-1,
                )
                top_p, top_id = probs.max(dim=-1)
                tops.append(top_p)
                top_ids.append(top_id)
                label_ps.append(probs.gather(1, labels[lo : lo + args.chunk, None]).squeeze(1))
            # One device-to-host copy per record.
            top_p = torch.cat(tops).cpu().numpy()
            top_id = torch.cat(top_ids).cpu().numpy()
            label_p = torch.cat(label_ps).cpu().numpy()
            agree = top_id == item["labels"]

            kind = item["kind"]
            cell = (np.full(len(agree), kind), item["regions"], item["buckets"])
            np.add.at(count, cell, 1)
            np.add.at(agree_sum, cell, agree.astype(np.int64))
            np.add.at(top_sum, cell, top_p)
            np.add.at(label_sum, cell, label_p)

            stats = sample_stats[KINDS[kind]]
            for key in STAT_KEYS:
                stats[key].append(item["stats"][key])
            stats["sample_agreement"].append(float(agree.mean()))

            # Reservoir sample, so the examples span every file scored.
            for k in np.flatnonzero(~agree):
                mismatches += 1
                slot = len(examples) if len(examples) < args.examples else random.randrange(mismatches)
                if slot >= args.examples:
                    continue
                pos = int(item["positions"][k])
                ids = item["ids"]
                example = {
                    "file": item["path"],
                    "type": KINDS[kind],
                    "region": REGIONS[item["regions"][k]],
                    "offset": int(item["offsets"][k]),
                    "context": tokenizer.decode(ids[max(0, pos - 24) : pos].tolist()),
                    "label": tokenizer.decode([int(ids[pos])]),
                    "target_top1": tokenizer.decode([int(top_id[k])]),
                    "p_label": round(float(label_p[k]), 4),
                    "p_top1": round(float(top_p[k]), 4),
                }
                if slot == len(examples):
                    examples.append(example)
                else:
                    examples[slot] = example
            if done % 10 == 0:
                running = {
                    KINDS[k]: f"{agree_sum[k].sum() / count[k].sum():.3f}"
                    for k in range(len(KINDS))
                    if count[k].sum()
                }
                progress.set_postfix(agree=running, refresh=False)

    rows = []
    for k, kind in enumerate(KINDS):
        for r, region in enumerate(REGIONS):
            for b, bucket in enumerate(BUCKET_NAMES):
                n = int(count[k, r, b])
                if n == 0:
                    continue
                rows.append(
                    {
                        "type": kind,
                        "region": region,
                        "offset": bucket,
                        "labels": n,
                        "agreement": agree_sum[k, r, b] / n,
                        "mean_p_top1": top_sum[k, r, b] / n,
                        "mean_p_label": label_sum[k, r, b] / n,
                    }
                )

    print("\nlabel == target greedy, by sample type / region / offset inside the turn")
    print(f"{'type':<6} {'region':<10} {'offset':<12} {'labels':>8} {'agree':>7} {'p_top1':>7} {'p_label':>7}")
    for r in rows:
        print(
            f"{r['type']:<6} {r['region']:<10} {r['offset']:<12} {r['labels']:>8} "
            f"{r['agreement']:>7.3f} {r['mean_p_top1']:>7.3f} {r['mean_p_label']:>7.3f}"
        )

    summary = {
        kind: {k: describe(v) for k, v in s.items()}
        for kind, s in sample_stats.items()
        if s["turns"]
    }
    for kind, s in sample_stats.items():
        n = len(s["turns"])
        if n == 0:
            continue
        print(f"\n[{kind}] {n} samples")
        for key in (
            "sequence_tokens",
            "reasoning_tokens",
            "content_tokens",
            "anchor_coverage",
            "loop_fraction",
            "sample_agreement",
        ):
            d = summary[kind][key]
            print(f"  {key:<18} mean {d['mean']:.3f}  p50 {d['p50']:.3f}  p90 {d['p90']:.3f}  max {d['max']:.3f}")
        multi = sum(1 for t in s["turns"] if t > 1)
        long_reasoning = sum(1 for t in s["reasoning_tokens"] if t > 4096)
        loops = sum(1 for f in s["loop_fraction"] if f > 0.2)
        low = sum(1 for a in s["sample_agreement"] if a < 0.9)
        print(f"  multi-turn {multi / n:.1%}  reasoning>4096 {long_reasoning / n:.1%}  "
              f"loop>0.2 {loops / n:.1%}  sample agreement<0.9 {low / n:.1%}")

    print(f"\n{len(examples)} random mismatches of {mismatches}")
    for ex in examples:
        print(json.dumps(ex, ensure_ascii=False))

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"cells": rows, "samples": summary, "mismatches": examples}, f,
                      ensure_ascii=False, indent=1)
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
