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

  python scripts/diagnose_label_agreement.py \\
      --features /path/to/hidden_states --target /path/to/Qwen3.8-27B \\
      --num-samples 2000 --output agreement.json
"""

import argparse
import glob
import gzip
import io
import json
import os
import random
from collections import defaultdict

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

BUCKETS = (0, 512, 1024, 2048, 4096, 8192, 16384, 32768)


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
    parser.add_argument("--chunk", type=int, default=128)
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
    paths = glob.glob(os.path.join(features, "**", "data_*.ckpt"), recursive=True)
    paths += glob.glob(os.path.join(features, "**", "data_*.ckpt.gz"), recursive=True)
    return sorted(paths)


def supervised_runs(mask):
    """Contiguous supervised spans, i.e. one per assistant turn."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def bucket_of(offset):
    for lo, hi in zip(BUCKETS, BUCKETS[1:]):
        if offset < hi:
            return f"{lo}-{hi}"
    return f"{BUCKETS[-1]}+"


def loop_fraction(ids, n):
    """Share of positions whose n-gram already occurred earlier in ``ids``."""
    if len(ids) <= n:
        return 0.0
    seen, repeated = set(), 0
    for i in range(len(ids) - n + 1):
        gram = tuple(ids[i : i + n])
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / (len(ids) - n + 1)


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
    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.target, trust_remote_code=True)
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    lm_head = load_lm_head(args.target, args.lm_head_key).to(device)
    print(f"device={device} lm_head={tuple(lm_head.shape)} {lm_head.dtype}")

    paths = list_records(args.features)
    if not paths:
        raise SystemExit(f"no data_*.ckpt under {args.features}")
    if args.num_samples and len(paths) > args.num_samples:
        paths = random.sample(paths, args.num_samples)
    print(f"scoring {len(paths)} records")

    # (type, region, bucket) -> [n, agree, sum p_top1, sum p_label]
    cells = defaultdict(lambda: [0, 0, 0.0, 0.0])
    sample_stats = defaultdict(lambda: defaultdict(list))
    examples = []
    mismatches = 0

    for done, path in enumerate(paths, 1):
        raw = load_record(path)
        ids = raw["input_ids"].reshape(-1).tolist()
        mask = (raw["loss_mask"].reshape(-1) > 0.5).tolist()
        last = raw["target_last_hidden_states"]
        last = last.reshape(-1, last.shape[-1])
        if last.shape[0] != len(ids):
            print(f"skip {path}: {last.shape[0]} states for {len(ids)} ids")
            continue

        runs = supervised_runs(mask)
        labels = []  # (position, region, offset in turn)
        is_cot = False
        reasoning_ids, reasoning_len, content_len = [], 0, 0
        for start, end in runs:
            turn = ids[start:end]
            split = turn.index(think_end) if think_end in turn else len(turn)
            if tokenizer.decode(turn[:split]).strip():
                is_cot = True
            reasoning_ids.extend(turn[:split])
            reasoning_len += split
            content_len += len(turn) - split
            for offset in range(len(turn)):
                if start + offset == 0:
                    continue
                region = "reasoning" if offset <= split else "content"
                labels.append((start + offset, region, offset))
        if not labels:
            continue
        kind = "cot" if is_cot else "nocot"

        valid = sum(1 for i in range(len(mask) - 1) if mask[i] and mask[i + 1])
        stats = sample_stats[kind]
        stats["supervised_tokens"].append(sum(mask))
        stats["sequence_tokens"].append(len(ids))
        stats["reasoning_tokens"].append(reasoning_len)
        stats["content_tokens"].append(content_len)
        stats["turns"].append(len(runs))
        stats["anchor_coverage"].append(min(args.num_anchors, valid) / max(valid, 1))
        stats["loop_fraction"].append(loop_fraction(reasoning_ids, args.loop_ngram))

        if args.positions_per_sample and len(labels) > args.positions_per_sample:
            labels = random.sample(labels, args.positions_per_sample)
        positions = torch.tensor([p for p, _, _ in labels])
        targets = torch.tensor([ids[p] for p, _, _ in labels], device=device)
        agree_count = 0
        for lo in range(0, len(labels), args.chunk):
            hi = min(lo + args.chunk, len(labels))
            hidden = last[positions[lo:hi] - 1].to(device=device, dtype=lm_head.dtype)
            logits = torch.nn.functional.linear(hidden, lm_head).float()
            probs = torch.softmax(logits, dim=-1)
            top_p, top_id = probs.max(dim=-1)
            label_p = probs.gather(1, targets[lo:hi, None]).squeeze(1)
            agree = (top_id == targets[lo:hi]).tolist()
            agree_count += sum(agree)
            for k, ok in enumerate(agree):
                pos, region, offset = labels[lo + k]
                cell = cells[(kind, region, bucket_of(offset))]
                cell[0] += 1
                cell[1] += ok
                cell[2] += float(top_p[k])
                cell[3] += float(label_p[k])
                if not ok:
                    # Reservoir sample, so the examples span every file scored.
                    mismatches += 1
                    slot = len(examples) if len(examples) < args.examples else random.randrange(mismatches)
                    if slot >= args.examples:
                        continue
                    example = (
                        {
                            "file": path,
                            "type": kind,
                            "region": region,
                            "offset": offset,
                            "context": tokenizer.decode(ids[max(0, pos - 24) : pos]),
                            "label": tokenizer.decode([ids[pos]]),
                            "target_top1": tokenizer.decode([int(top_id[k])]),
                            "p_label": round(float(label_p[k]), 4),
                            "p_top1": round(float(top_p[k]), 4),
                        }
                    )
                    if slot == len(examples):
                        examples.append(example)
                    else:
                        examples[slot] = example
        stats["sample_agreement"].append(agree_count / len(labels))
        if done % 100 == 0:
            print(f"  {done}/{len(paths)}")

    rows = []
    for (kind, region, bucket), (n, agree, top_sum, label_sum) in sorted(
        cells.items(), key=lambda kv: (kv[0][0], kv[0][1], int(kv[0][2].split("-")[0].rstrip("+")))
    ):
        rows.append(
            {
                "type": kind,
                "region": region,
                "offset": bucket,
                "labels": n,
                "agreement": agree / n,
                "mean_p_top1": top_sum / n,
                "mean_p_label": label_sum / n,
            }
        )

    print("\nlabel == target greedy, by sample type / region / offset inside the turn")
    print(f"{'type':<6} {'region':<10} {'offset':<12} {'labels':>8} {'agree':>7} {'p_top1':>7} {'p_label':>7}")
    for r in rows:
        print(
            f"{r['type']:<6} {r['region']:<10} {r['offset']:<12} {r['labels']:>8} "
            f"{r['agreement']:>7.3f} {r['mean_p_top1']:>7.3f} {r['mean_p_label']:>7.3f}"
        )

    summary = {kind: {k: describe(v) for k, v in s.items()} for kind, s in sample_stats.items()}
    for kind, s in sample_stats.items():
        n = len(s["turns"])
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
