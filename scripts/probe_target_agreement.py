"""Ask the served target what it thinks of the corpus it is about to be distilled into.

Token-level format agreement says the drafter sees the same layout at training
and serving time. It says nothing about whether the corpus text is text this
target would ever produce. Training is teacher forcing -- ``server_capture``
prefills the dataset's ``input_ids`` with ``max_new_tokens=1`` and keeps the
hidden states -- so every corpus token the target considers unlikely is a
position where the drafter is taught a continuation that will not occur.

Two probes, both against a running vLLM server:

``--mode freerun``
    Prefill the record's prompt, stop at ``<think>\\n``, and greedily decode.
    Prints the token ids the target actually emits, next to the ids the corpus
    has at those positions. This answers "is the first decoded token really
    ``Here``".

``--mode teacher-force`` (default)
    Send the whole training token stream with ``echo`` and read the prompt
    logprobs back. Reports, over the loss-masked region and split at
    ``</think>``: mean NLL, perplexity, and the share of positions where the
    corpus token is the target's own argmax. That last number is the ceiling on
    any drafter's acceptance rate -- no drafter beats reproducing the target.

Usage::

    python scripts/probe_target_agreement.py \\
        --data-path  corpus.jsonl \\
        --tokenizer-path /opt/foundation_model/Qwen3.6-27B \\
        --base-url http://127.0.0.1:45008 --served-model-name qwen3 \\
        --record 0 --mode freerun

Prefix caching can return null logprobs for a cached prefill. If every
``token_logprobs`` entry comes back null, restart the server with
``--no-enable-prefix-caching`` for the measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from specforge.data.parse import (  # noqa: E402
    GeneralParser,
    GLMParser,
    HarmonyParser,
    ThinkingParser,
)
from specforge.data.template import TEMPLATE_REGISTRY  # noqa: E402

PARSERS = {
    "general": GeneralParser,
    "thinking": ThinkingParser,
    "glm": GLMParser,
    "openai-harmony": HarmonyParser,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:45008")
    parser.add_argument("--served-model-name", default="qwen3")
    parser.add_argument("--chat-template", default="qwen3.5")
    parser.add_argument("--conversations-key", default="conversations")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--num-records", type=int, default=1)
    parser.add_argument("--mode", choices=("teacher-force", "freerun"), default="teacher-force")
    parser.add_argument("--freerun-tokens", type=int, default=48)
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the request body and the local token stream, send nothing",
    )
    return parser.parse_args()


def post(url: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, payload, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:800]
        raise SystemExit(f"{url} returned {error.code}: {detail}") from error


def build_parser(tokenizer, template_name: str):
    template = TEMPLATE_REGISTRY.get(template_name)
    parser_class = PARSERS.get(template.parser_type)
    if parser_class is None:
        raise SystemExit(f"unsupported parser type {template.parser_type!r}")
    return parser_class(tokenizer, template)


def iter_records(path: str, start: int, count: int):
    with open(path, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            if index < start:
                continue
            if index >= start + count:
                return
            yield index, json.loads(line)


def token_id_from_placeholder(token: str) -> Optional[int]:
    if token.startswith("token_id:"):
        try:
            return int(token[len("token_id:") :])
        except ValueError:
            return None
    return None


def locate_regions(
    input_ids: Sequence[int], loss_mask: Sequence[int], think_close_id: int
) -> Tuple[int, int, int]:
    """Return ``(first_loss, close_index, last_loss)`` over the token stream."""
    loss_positions = [i for i, m in enumerate(loss_mask) if m]
    if not loss_positions:
        raise SystemExit("record carries no loss-masked tokens")
    first, last = loss_positions[0], loss_positions[-1]
    close = next(
        (i for i in range(first, last + 1) if input_ids[i] == think_close_id), -1
    )
    return first, close, last


def summarize(
    label: str,
    nlls: List[float],
    agreements: List[bool],
) -> None:
    if not nlls:
        print(f"  {label:<12} (no scored positions)")
        return
    mean_nll = sum(nlls) / len(nlls)
    ppl = math.exp(min(mean_nll, 700.0))
    top1 = 100.0 * sum(agreements) / len(agreements)
    print(
        f"  {label:<12} tokens={len(nlls):>6}  mean NLL={mean_nll:6.3f}  "
        f"ppl={ppl:9.2f}  top-1 一致={top1:5.1f}%"
    )


def run_teacher_force(args, tokenizer, parser, index, record) -> None:
    messages = record[args.conversations_key]
    ids_tensor, mask_tensor = parser.parse(messages, args.max_length)
    input_ids = [int(x) for x in ids_tensor.tolist()]
    loss_mask = [int(x) for x in mask_tensor.tolist()]

    close_id = tokenizer.convert_tokens_to_ids("</think>")
    first, close, last = locate_regions(input_ids, loss_mask, close_id)

    body = {
        "model": args.served_model_name,
        "prompt": input_ids,
        "max_tokens": 0,
        "echo": True,
        "logprobs": args.top_logprobs,
        "temperature": 0.0,
        "return_tokens_as_token_ids": True,
    }
    if args.dry_run:
        print(json.dumps({**body, "prompt": f"<{len(input_ids)} token ids>"}, indent=2))
        print(f"first loss={first}  </think>@{close}  last loss={last}")
        return

    result = post(f"{args.base_url}/v1/completions", body, args.timeout)
    logprobs = result["choices"][0].get("logprobs")
    if not logprobs:
        raise SystemExit("server returned no logprobs; is echo supported here?")
    token_logprobs = logprobs.get("token_logprobs") or []
    top_logprobs = logprobs.get("top_logprobs") or []
    if len(token_logprobs) < len(input_ids):
        print(
            f"warning: server returned {len(token_logprobs)} logprobs for "
            f"{len(input_ids)} prompt tokens; scoring the overlap only"
        )
    if all(x is None for x in token_logprobs):
        raise SystemExit(
            "every token_logprob is null -- the prefill was served from cache. "
            "Restart with --no-enable-prefix-caching."
        )

    print(f"\n=== record {index}: 目标模型对语料的认可度 ===")
    print(f"序列 {len(input_ids)} token,loss 区间 [{first}, {last}],</think> @ {close}")

    # The first token the target would have to produce on its own.
    print(f"\n--- 第一个生成位 (index {first}) ---")
    corpus_first = input_ids[first]
    print(f"语料给的 token : {corpus_first}  {tokenizer.decode([corpus_first])!r}")
    if first < len(top_logprobs) and top_logprobs[first]:
        ranked = sorted(top_logprobs[first].items(), key=lambda kv: -kv[1])
        print(f"目标模型 top-{len(ranked)}:")
        for rank, (token, logprob) in enumerate(ranked, 1):
            tid = token_id_from_placeholder(token)
            text = tokenizer.decode([tid]) if tid is not None else token
            hit = "  <== 语料就是它" if tid == corpus_first else ""
            print(f"  {rank}. {tid!s:>7} {text!r:<20} logprob={logprob:8.4f} p={math.exp(logprob):6.2%}{hit}")

    regions = {
        "思维链": range(first, close if close >= 0 else last + 1),
        "答案": range(close, last + 1) if close >= 0 else range(0, 0),
        "全部loss": range(first, last + 1),
    }
    print("\n--- 分段统计 ---")
    for label, span in regions.items():
        nlls: List[float] = []
        agreements: List[bool] = []
        for i in span:
            if i >= len(token_logprobs) or not loss_mask[i]:
                continue
            logprob = token_logprobs[i]
            if logprob is None:
                continue
            nlls.append(-logprob)
            top = top_logprobs[i] if i < len(top_logprobs) else None
            if top:
                best = max(top.items(), key=lambda kv: kv[1])[0]
                agreements.append(token_id_from_placeholder(best) == input_ids[i])
        summarize(label, nlls, agreements)
    print(
        "\n  top-1 一致率 = 语料 token 恰好是目标模型 argmax 的比例,"
        "是任何 drafter 接受率的天花板。"
    )


def run_freerun(args, tokenizer, parser, index, record) -> None:
    messages = record[args.conversations_key]
    ids_tensor, mask_tensor = parser.parse(messages, args.max_length)
    input_ids = [int(x) for x in ids_tensor.tolist()]
    loss_mask = [int(x) for x in mask_tensor.tolist()]
    first = next(i for i, m in enumerate(loss_mask) if m)
    prompt_ids = input_ids[:first]

    body = {
        "model": args.served_model_name,
        "prompt": prompt_ids,
        "max_tokens": args.freerun_tokens,
        "temperature": 0.0,
        "logprobs": 0,
        "return_tokens_as_token_ids": True,
    }
    print(f"\n=== record {index}: 自由生成 ===")
    print(f"prefill {len(prompt_ids)} token,结尾 = "
          f"{[tokenizer.decode([t]) for t in prompt_ids[-5:]]!r}")
    if args.dry_run:
        print(json.dumps({**body, "prompt": f"<{len(prompt_ids)} token ids>"}, indent=2))
        return

    result = post(f"{args.base_url}/v1/completions", body, args.timeout)
    choice = result["choices"][0]
    emitted = [
        token_id_from_placeholder(t)
        for t in ((choice.get("logprobs") or {}).get("tokens") or [])
    ]

    print(f"\n{'idx':>4} {'目标模型生成':>28} | {'语料对应位':>28}  一致?")
    print("-" * 78)
    for offset, produced in enumerate(emitted):
        corpus_pos = first + offset
        corpus = input_ids[corpus_pos] if corpus_pos < len(input_ids) else None
        left = f"{produced}:{tokenizer.decode([produced])!r}" if produced is not None else "?"
        right = f"{corpus}:{tokenizer.decode([corpus])!r}" if corpus is not None else "——"
        same = "OK" if produced == corpus else "差异"
        print(f"{corpus_pos:>4} {left:>28} | {right:>28}  {same}")

    matched = sum(
        1
        for offset, produced in enumerate(emitted)
        if first + offset < len(input_ids) and produced == input_ids[first + offset]
    )
    print(f"\n贪心前 {len(emitted)} 个 token 与语料逐位相同的有 {matched} 个")
    print("\n目标模型自己写的开头:")
    print(f"  {choice.get('text', '')[:300]!r}")
    print("语料里的开头:")
    print(f"  {tokenizer.decode(input_ids[first:first + args.freerun_tokens])[:300]!r}")


def main() -> int:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, trust_remote_code=True
    )
    parser = build_parser(tokenizer, args.chat_template)

    runner = run_freerun if args.mode == "freerun" else run_teacher_force
    for index, record in iter_records(args.data_path, args.record, args.num_records):
        runner(args, tokenizer, parser, index, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
