"""Prove that what SpecForge trains on is what vLLM will decode at serving time.

The drafter is trained by teacher forcing: ``ServerInputAdapter`` posts the
dataset's ``input_ids`` to the target with ``max_new_tokens=1`` and keeps the
captured hidden states, so the dataset's token stream *is* the training signal.
Serving builds its token stream from the same tokenizer chat template, but with
``add_generation_prompt=True`` and the assistant text supplied by the target
itself. This script renders both and diffs them token by token.

Two modes:

``--record N`` / ``--show``
    Dump one record: the training text, the loss-masked span, the serving
    prompt, and the first index where the two token streams diverge.

(default)
    Scan the whole corpus for the render hazards this corpus shape is exposed
    to -- see ``HAZARDS`` below -- and print a count for each.

Usage::

    python scripts/check_chat_format_consistency.py \
        --data-path /path/to/qwen3_6_600k_distill_4096.jsonl \
        --tokenizer-path /opt/foundation_model/Qwen3.6-27B \
        --chat-template qwen3.5 --max-length 4096

    python scripts/check_chat_format_consistency.py ... --show --record 0

``--last-turn``
    For agent rows written by ``regenerate_train_data.py --regen-last-turn``:
    the serving prompt is every message but the last (with the row's
    ``tools``), only the last assistant turn is supervised, and a row that
    carries ``regen_token_ids`` (``--return-token-ids``) is compared against
    the exact tokens vLLM prefilled and sampled rather than a reconstruction::

    python scripts/check_chat_format_consistency.py ... --last-turn --show --record 0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, Iterator, List, Tuple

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

HAZARDS = {
    "no_assistant_span": (
        "no loss mask at all: the assistant regex matched nothing, so the row "
        "contributes zero trainable tokens"
    ),
    "multi_turn_history_dropped": (
        "multi-turn row: the template strips <think> from every assistant turn "
        "but the last, so only the last turn carries a loss mask"
    ),
    "multiple_close_think": (
        "content holds more than one </think>: the template keeps the text "
        "before the FIRST and after the LAST, silently deleting what is between"
    ),
    "no_close_think": (
        "content holds no </think>: renders as the empty-thinking form "
        "<think>\\n\\n</think>\\n\\n, i.e. this row teaches the drafter to skip "
        "reasoning"
    ),
    "reasoning_content_empty": (
        "FATAL: reasoning_content is an empty string, which short-circuits the "
        "template's </think> split -- the whole chain of thought leaks into the "
        "answer channel"
    ),
    "unbalanced_open_think": (
        "content holds a <think> that the split will discard along with "
        "everything before it"
    ),
    "tool_call_python_literal": (
        "a supervised tool call has a true/false/null argument: the template "
        "renders scalars with |string, i.e. True/False/None, not the JSON the "
        "target wrote"
    ),
    "token_ids_mismatch": (
        "the training tokens differ from the regen_token_ids the server "
        "returned (prompt + completion)"
    ),
    "content_needs_trim": (
        "content has leading/trailing whitespace that the template's |trim "
        "removes; harmless but the raw text is not what gets tokenized"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--chat-template", default="qwen3.5")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0, help="0 scans everything")
    parser.add_argument("--record", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="dump one record")
    parser.add_argument(
        "--conversations-key",
        default="conversations",
        help="the field holding the message list",
    )
    parser.add_argument(
        "--last-turn",
        action="store_true",
        help=(
            "rows from regenerate_train_data.py --regen-last-turn: supervise "
            "and check the last assistant turn only"
        ),
    )
    return parser.parse_args()


def iter_records(path: str, limit: int) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with open(path, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            if limit and index >= limit:
                return
            yield index, json.loads(line)


def build_parser(tokenizer, template_name: str):
    template = TEMPLATE_REGISTRY.get(template_name)
    parser_class = PARSERS.get(template.parser_type)
    if parser_class is None:
        raise ValueError(f"unsupported parser type {template.parser_type!r}")
    return parser_class(tokenizer, template), template


def record_tools(record: Dict[str, Any]) -> List[Dict[str, Any]] | None:
    """The row's tool schemas, as the training loader hands them to the parser."""
    tools = record.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools) if tools.strip() else None
    return tools or None


def render_training_text(
    parser, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]] | None = None
) -> str:
    """Reproduce the exact string GeneralParser.parse tokenizes."""
    prepared = [parser._sanitize_message(parser._normalize_message(m)) for m in messages]
    kwargs = {}
    if parser.chat_template.enable_thinking:
        kwargs["enable_thinking"] = True
    return parser.apply_chat_template(prepared, tool=tools, **kwargs)


def has_python_literal_argument(message: Dict[str, Any]) -> bool:
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, str):
        tool_calls = json.loads(tool_calls)
    for call in tool_calls or []:
        arguments = (call.get("function") or {}).get("arguments") or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
        if any(value is None or isinstance(value, bool) for value in arguments.values()):
            return True
    return False


def classify(
    messages: List[Dict[str, Any]], rendered: str, parser, last_turn: bool = False
) -> List[str]:
    found = []
    assistants = [m for m in messages if m.get("role") in ("assistant", "gpt")]
    if last_turn:
        # The prefix is the prompt the target was given, so only the turn it
        # wrote can disagree with what it would decode.
        assistants = assistants[-1:]
    elif len(assistants) > 1:
        found.append("multi_turn_history_dropped")
    for message in assistants:
        if has_python_literal_argument(message):
            found.append("tool_call_python_literal")
        content = message.get("content") or message.get("value") or ""
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and not reasoning.strip():
            found.append("reasoning_content_empty")
            continue
        if isinstance(reasoning, str):
            continue
        closes = content.count("</think>")
        if closes > 1:
            found.append("multiple_close_think")
        elif closes == 0:
            found.append("no_close_think")
        if content.count("<think>") and closes:
            found.append("unbalanced_open_think")
        if content != content.strip():
            found.append("content_needs_trim")
    if not re.search(parser.assistant_pattern, rendered, re.DOTALL):
        found.append("no_assistant_span")
    return found


def show_record(tokenizer, parser, template, record, key: str, max_length: int) -> None:
    messages = record[key]
    rendered = render_training_text(parser, messages)
    input_ids, loss_mask = parser.parse(messages, max_length)

    print("=" * 78)
    print("TRAINING TEXT  (apply_chat_template, add_generation_prompt=False)")
    print("=" * 78)
    print(repr(rendered))

    matches = list(re.finditer(parser.assistant_pattern, rendered, re.DOTALL))
    print(f"\nassistant_pattern = {parser.assistant_pattern!r}")
    print(f"matched spans     = {len(matches)}")
    print(f"tokens            = {len(input_ids)}  loss tokens = {int(loss_mask.sum())}")

    if int(loss_mask.sum()):
        indices = (loss_mask == 1).nonzero().flatten().tolist()
        first, last = indices[0], indices[-1]
        print("\n--- boundary of the loss mask (train) ---")
        for i in range(max(0, first - 4), min(len(input_ids), first + 3)):
            flag = "*" if loss_mask[i] else " "
            print(f"  {flag} {i:6d} {int(input_ids[i]):7d} {tokenizer.decode([int(input_ids[i])])!r}")
        print("   ...")
        for i in range(max(0, last - 3), len(input_ids)):
            flag = "*" if loss_mask[i] else " "
            print(f"  {flag} {i:6d} {int(input_ids[i]):7d} {tokenizer.decode([int(input_ids[i])])!r}")

    # Serving side: the prompt vLLM builds, plus the assistant text the target
    # would emit into it.
    prompt_messages = []
    for message in messages:
        role = message.get("role", message.get("from"))
        if role in ("assistant", "gpt"):
            break
        prompt_messages.append(
            {"role": role, "content": message.get("content") or message.get("value")}
        )
    serving_prompt = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    print("\n" + "=" * 78)
    print("SERVING PROMPT  (add_generation_prompt=True) -- what vLLM prefills")
    print("=" * 78)
    print(repr(serving_prompt))

    if len(prompt_messages) + 1 == len(messages):
        assistant = messages[-1]
        content = assistant.get("content") or assistant.get("value") or ""
        reasoning = assistant.get("reasoning_content")
        if isinstance(reasoning, str):
            generated = reasoning.strip() + "\n</think>\n\n" + content.strip()
        elif "</think>" in content:
            head, _, tail = content.partition("</think>")
            generated = head.strip() + "\n</think>\n\n" + tail.strip()
        else:
            generated = "\n</think>\n\n" + content.strip()
        serving_ids = tokenizer(
            serving_prompt + generated + "<|im_end|>", add_special_tokens=False
        ).input_ids
        train_ids = input_ids.tolist()
        print("\n" + "=" * 78)
        print("TOKEN DIFF  train vs serving")
        print("=" * 78)
        print(f"len(train)={len(train_ids)}  len(serving)={len(serving_ids)}")
        common = min(len(train_ids), len(serving_ids))
        divergence = next(
            (i for i in range(common) if train_ids[i] != serving_ids[i]), None
        )
        if divergence is None:
            print("no divergence over the common prefix")
        else:
            print(f"first divergence at index {divergence}:")
            print(f"  train   {train_ids[divergence]} {tokenizer.decode([train_ids[divergence]])!r}")
            print(f"  serving {serving_ids[divergence]} {tokenizer.decode([serving_ids[divergence]])!r}")
        if len(train_ids) > len(serving_ids):
            extra = train_ids[len(serving_ids):]
            masked = [int(loss_mask[i]) for i in range(len(serving_ids), len(train_ids))]
            print(
                "train has trailing tokens serving never reaches: "
                f"{[tokenizer.decode([t]) for t in extra]!r} (loss_mask={masked})"
            )
        elif len(serving_ids) > len(train_ids):
            print(
                "serving has trailing tokens training never sees: "
                f"{[tokenizer.decode([t]) for t in serving_ids[len(train_ids):]]!r}"
            )


def first_divergence(left: List[int], right: List[int]) -> int | None:
    common = min(len(left), len(right))
    return next((i for i in range(common) if left[i] != right[i]), None)


def last_turn_streams(
    tokenizer, parser, record: Dict[str, Any], key: str, max_length: int
) -> Dict[str, Any]:
    """Tokenize a --regen-last-turn row both ways.

    ``expected_ids`` is what serving actually ran -- the server's own
    ``regen_token_ids`` when the row has them -- and ``None`` otherwise, since
    a structured tool call cannot be turned back into the target's raw text
    without the very template under test.
    """
    messages = record[key]
    tools = record_tools(record)
    input_ids, loss_mask = parser.parse(
        messages, max_length, train_only_last_turn=True, tool=tools or []
    )
    prepared = [parser._sanitize_message(parser._normalize_message(m)) for m in messages]
    reasoning = prepared[-1].get("reasoning_content")
    serving_prompt = tokenizer.apply_chat_template(
        prepared[:-1],
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=isinstance(reasoning, str) and bool(reasoning.strip()),
    )
    prompt_ids = tokenizer(serving_prompt, add_special_tokens=False).input_ids
    regen = record.get("regen_token_ids") or {}
    expected_ids = None
    if isinstance(regen.get("prompt"), list) and isinstance(regen.get("completion"), list):
        expected_ids = list(regen["prompt"]) + list(regen["completion"])
    return {
        "messages": messages,
        "tools": tools,
        "train_ids": input_ids.tolist(),
        "loss_mask": loss_mask.tolist(),
        "serving_prompt": serving_prompt,
        "prompt_ids": prompt_ids,
        "server_prompt_ids": regen.get("prompt"),
        "expected_ids": expected_ids,
    }


def token_ids_mismatch(streams: Dict[str, Any]) -> bool:
    expected, train = streams["expected_ids"], streams["train_ids"]
    if expected is None:
        return False
    # Training closes the turn with "<|im_end|>\n"; the server stops at the
    # end-of-turn token, so the train stream may run one token longer.
    return len(train) < len(expected) or first_divergence(train, expected) is not None


def show_last_turn_record(tokenizer, parser, record, key: str, max_length: int) -> None:
    streams = last_turn_streams(tokenizer, parser, record, key, max_length)
    train_ids, loss_mask = streams["train_ids"], streams["loss_mask"]
    rendered = render_training_text(parser, streams["messages"], streams["tools"])
    decode = lambda ids: tokenizer.decode(ids)  # noqa: E731

    print("=" * 78)
    print("TRAINING TEXT  (apply_chat_template with the row's tools)")
    print("=" * 78)
    print(repr(rendered))
    masked = [i for i, flag in enumerate(loss_mask) if flag]
    print(f"\ntokens = {len(train_ids)}  loss tokens = {len(masked)}")
    if masked:
        contiguous = masked == list(range(masked[0], masked[-1] + 1))
        print(f"supervised span = [{masked[0]}, {masked[-1]}]  contiguous = {contiguous}")
        print(f"supervised text = {decode(train_ids[masked[0]:masked[-1] + 1])!r}")

    print("\n" + "=" * 78)
    print("SERVING PROMPT  (every message but the last, add_generation_prompt=True)")
    print("=" * 78)
    print(repr(streams["serving_prompt"]))
    prompt_ids = streams["prompt_ids"]
    divergence = first_divergence(train_ids, prompt_ids)
    print(f"\nlen(prompt) = {len(prompt_ids)}")
    if divergence is None and len(train_ids) >= len(prompt_ids):
        print("training tokens start with the serving prompt")
    else:
        print(f"training tokens leave the serving prompt at index {divergence}")
    if masked:
        offset = masked[0] - len(prompt_ids)
        print(
            f"loss mask starts {offset:+d} tokens from the end of the prompt "
            "(0 = exactly where the target starts writing)"
        )

    server_prompt = streams["server_prompt_ids"]
    if server_prompt is None:
        print(
            "\nno regen_token_ids on this row: the completion cannot be checked "
            "token by token (regenerate with --return-token-ids)"
        )
        return
    print("\n" + "=" * 78)
    print("TOKEN DIFF  train vs regen_token_ids (what the server ran)")
    print("=" * 78)
    local = first_divergence(prompt_ids, server_prompt)
    if local is None and len(prompt_ids) == len(server_prompt):
        print("local serving prompt == server prompt_token_ids")
    else:
        print(f"local serving prompt and server prompt_token_ids differ at index {local}")
    expected = streams["expected_ids"]
    divergence = first_divergence(train_ids, expected)
    print(f"len(train)={len(train_ids)}  len(server)={len(expected)}")
    if divergence is None:
        print("no divergence over the common prefix")
    else:
        print(f"first divergence at index {divergence}:")
        print(f"  train   {decode(train_ids[divergence:divergence + 12])!r}")
        print(f"  server  {decode(expected[divergence:divergence + 12])!r}")
    if len(train_ids) > len(expected):
        extra = train_ids[len(expected):]
        print(
            f"train has trailing tokens the server never produced: {decode(extra)!r} "
            f"(loss_mask={loss_mask[len(expected):]})"
        )
    elif len(expected) > len(train_ids):
        print(f"server has trailing tokens training never sees: {decode(expected[len(train_ids):])!r}")


def main() -> int:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, trust_remote_code=True
    )
    parser, template = build_parser(tokenizer, args.chat_template)
    print(f"chat template {args.chat_template!r}: {template.model_dump()}\n")

    if args.show:
        for index, record in iter_records(args.data_path, args.record + 1):
            if index == args.record and args.last_turn:
                show_last_turn_record(
                    tokenizer, parser, record, args.conversations_key, args.max_length
                )
                return 0
            if index == args.record:
                show_record(
                    tokenizer, parser, template, record, args.conversations_key,
                    args.max_length,
                )
                return 0
        print(f"record {args.record} not found")
        return 1

    counts: Counter = Counter()
    total = 0
    examples: Dict[str, int] = {}
    for index, record in iter_records(args.data_path, args.limit):
        messages = record.get(args.conversations_key)
        if not messages:
            counts["missing_conversations"] += 1
            continue
        total += 1
        rendered = render_training_text(parser, messages, record_tools(record))
        hazards = set(classify(messages, rendered, parser, last_turn=args.last_turn))
        if args.last_turn and record.get("regen_token_ids"):
            streams = last_turn_streams(
                tokenizer, parser, record, args.conversations_key, args.max_length
            )
            if token_ids_mismatch(streams):
                hazards.add("token_ids_mismatch")
        for hazard in hazards:
            counts[hazard] += 1
            examples.setdefault(hazard, index)

    print(f"scanned {total} records from {args.data_path}\n")
    if not counts:
        print("clean: no render hazards found")
        return 0
    width = max(len(name) for name in counts)
    for hazard, count in counts.most_common():
        share = 100.0 * count / total if total else 0.0
        print(f"{hazard:<{width}}  {count:>8d}  {share:6.2f}%  (first at record {examples.get(hazard)})")
        description = HAZARDS.get(hazard)
        if description:
            print(f"{'':<{width}}  {description}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
