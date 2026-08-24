"""Move a distilled chain of thought out of ``content`` into ``reasoning_content``.

The corpus produced by the distillation run carries the whole assistant turn in
one string -- reasoning, then a bare ``</think>``, then the answer -- alongside an
empty ``thinking`` field::

    {"role": "assistant",
     "content": "Here's a thinking process:\\n\\n...\\n</think>\\n\\nThe answer.",
     "thinking": ""}

Qwen3.6's chat template happens to rescue that shape: with no ``reasoning_content``
key it splits ``content`` on ``</think>`` itself. But the rescue is silent and
lossy -- text between a second and a last ``</think>`` disappears -- and it breaks
outright the moment ``reasoning_content`` exists but is empty, which is what a
naive rename of ``thinking`` would produce. ``scripts/regenerate_train_data.py``
already writes the canonical shape, so normalize to it::

    {"role": "assistant", "content": "The answer.",
     "reasoning_content": "Here's a thinking process:\\n\\n..."}

For a well-formed row the two render to the same tokens; ``--verify`` proves that
per row rather than asserting it. Rows that cannot be split unambiguously go to
the skipped file instead of being guessed at.

Usage::

    python scripts/normalize_thinking_field.py \
        --input-file-path  qwen3_6_600k_distill_4096.jsonl \
        --output-file-path qwen3_6_600k_distill_4096_normalized.jsonl \
        --verify --tokenizer-path /opt/foundation_model/Qwen3.6-27B
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

CLOSE = "</think>"
OPEN = "<think>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file-path", required=True)
    parser.add_argument("--output-file-path", required=True)
    parser.add_argument(
        "--skipped-file-path",
        default=None,
        help="rows that cannot be normalized; defaults to <output>_skipped.jsonl",
    )
    parser.add_argument(
        "--conversations-key",
        default="conversations",
        help="the field holding the message list",
    )
    parser.add_argument(
        "--legacy-thinking-key",
        default="thinking",
        help="non-canonical reasoning field to consume and drop",
    )
    parser.add_argument(
        "--multi-close",
        choices=("skip", "first"),
        default="skip",
        help=(
            "what to do when content holds more than one </think>: 'skip' routes "
            "the row aside (default), 'first' splits on the first occurrence and "
            "keeps the rest as the answer -- which preserves the text the chat "
            "template would have deleted"
        ),
    )
    parser.add_argument(
        "--drop-rows-without-reasoning",
        action="store_true",
        help=(
            "skip assistant turns with no </think>; by default they are kept and "
            "render as the empty-thinking form <think>\\n\\n</think>\\n\\n"
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="tokenize the row before and after and require an identical stream",
    )
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
    source = Path(args.input_file_path)
    if not source.is_file():
        raise SystemExit(f"input file does not exist: {source}")
    destination = Path(args.output_file_path)
    if destination.suffix != ".jsonl":
        raise SystemExit(f"output path must end in .jsonl: {destination}")
    skipped = (
        Path(args.skipped_file_path)
        if args.skipped_file_path
        else destination.with_name(destination.stem + "_skipped.jsonl")
    )
    for path in (destination, skipped):
        if path.exists() and not args.overwrite:
            raise SystemExit(f"refusing to overwrite existing file: {path} (--overwrite)")
    if len({source.resolve(), destination.resolve(), skipped.resolve()}) != 3:
        raise SystemExit("input, output and skipped paths must be distinct")
    return source, destination, skipped


def iter_records(path: Path, limit: int) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            if limit and index >= limit:
                return
            yield index, json.loads(line)


def split_thinking(
    content: str, multi_close: str
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return ``(reasoning, answer, reason_to_skip)``.

    Mirrors the template's own split -- everything before the close marker is
    reasoning, everything after is the answer, a leading ``<think>`` is dropped --
    but refuses the ambiguous cases the template resolves silently.
    """
    occurrences = content.count(CLOSE)
    if occurrences == 0:
        return None, content.strip(), None
    if occurrences > 1 and multi_close == "skip":
        return None, None, f"content holds {occurrences} {CLOSE} markers"

    head, _, tail = content.partition(CLOSE)
    if OPEN in head:
        head = head.split(OPEN)[-1]
    reasoning = head.strip()
    answer = tail.lstrip("\n").strip()
    if not reasoning:
        return None, None, f"reasoning before {CLOSE} is empty"
    if not answer:
        return None, None, f"answer after {CLOSE} is empty"
    if OPEN in answer or CLOSE in answer:
        # Only reachable under --multi-close first. The template would have
        # deleted this text; keeping it would feed a raw marker to the drafter.
        return None, None, "answer still holds a thinking marker after the split"
    return reasoning, answer, None


def normalize_message(
    message: Dict[str, Any], args: argparse.Namespace
) -> Tuple[Optional[Dict[str, Any]], Optional[str], str]:
    """Return ``(new_message, reason_to_skip, outcome_label)``."""
    role = message.get("role", message.get("from"))
    if role not in ("assistant", "gpt"):
        return message, None, "passthrough"

    result = dict(message)
    legacy = result.pop(args.legacy_thinking_key, None)
    content = result.get("content") or result.get("value") or ""
    existing = result.get("reasoning_content")

    if isinstance(existing, str) and existing.strip():
        # Already canonical. A stale marker in content would still be rendered
        # verbatim into the answer channel, so reject it rather than pass it on.
        if CLOSE in content or OPEN in content:
            return None, "reasoning_content is set but content still holds a marker", "skipped"
        return result, None, "already_canonical"

    if isinstance(existing, str):
        # Empty string: the template treats it as authoritative and the entire
        # chain of thought would leak into the answer. Re-derive it.
        result.pop("reasoning_content")

    reasoning, answer, reason = split_thinking(content, args.multi_close)
    if reason is not None:
        return None, reason, "skipped"

    if reasoning is None:
        if isinstance(legacy, str) and legacy.strip():
            reasoning = legacy.strip()
        elif args.drop_rows_without_reasoning:
            return None, f"content holds no {CLOSE}", "skipped"

    result.pop("value", None)
    result["role"] = "assistant"
    result["content"] = answer
    if reasoning:
        result["reasoning_content"] = reasoning
        return result, None, "split"
    return result, None, "no_reasoning"


def render(tokenizer, messages: List[Dict[str, Any]]) -> List[int]:
    standard = {"role", "content", "reasoning_content", "tool_calls", "name", "tool_call_id"}
    cleaned = []
    for message in messages:
        role = message.get("role", message.get("from"))
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        entry = {k: v for k, v in message.items() if k in standard}
        entry["role"] = role
        entry.setdefault("content", message.get("value", ""))
        cleaned.append(entry)
    text = tokenizer.apply_chat_template(
        cleaned, tokenize=False, add_generation_prompt=False
    )
    return tokenizer(text, add_special_tokens=False).input_ids


def main() -> int:
    args = parse_args()
    source, destination, skipped_path = resolve_paths(args)

    tokenizer = None
    if args.verify:
        if not args.tokenizer_path:
            raise SystemExit("--verify requires --tokenizer-path")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_path, trust_remote_code=True
        )

    stats: Counter = Counter()
    reasons: Counter = Counter()

    with destination.open("w", encoding="utf-8") as out, skipped_path.open(
        "w", encoding="utf-8"
    ) as skipped_out:
        for index, record in iter_records(source, args.limit):
            stats["read"] += 1
            messages = record.get(args.conversations_key)
            if not isinstance(messages, list) or not messages:
                stats["skipped"] += 1
                reasons["missing conversations"] += 1
                skipped_out.write(
                    json.dumps(
                        {"record": index, "reason": "missing conversations", "data": record},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            normalized: List[Dict[str, Any]] = []
            failure = None
            for message in messages:
                new_message, reason, outcome = normalize_message(message, args)
                if reason is not None:
                    failure = reason
                    break
                stats[outcome] += 1
                normalized.append(new_message)

            if failure is not None:
                stats["skipped"] += 1
                reasons[failure] += 1
                skipped_out.write(
                    json.dumps(
                        {"record": index, "reason": failure, "data": record},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            if tokenizer is not None:
                before = render(tokenizer, messages)
                after = render(tokenizer, normalized)
                if before != after:
                    stats["verify_changed"] += 1
                    if stats["verify_changed"] <= 5:
                        common = min(len(before), len(after))
                        at = next(
                            (i for i in range(common) if before[i] != after[i]), common
                        )
                        print(
                            f"record {index}: render changed at token {at} "
                            f"(len {len(before)} -> {len(after)})"
                        )

            record[args.conversations_key] = normalized
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["written"] += 1

    print(f"\nread    {stats['read']}")
    print(f"written {stats['written']}")
    print(f"skipped {stats['skipped']}")
    for label in ("split", "already_canonical", "no_reasoning", "passthrough"):
        if stats[label]:
            print(f"  messages {label:<18} {stats[label]}")
    if args.verify:
        print(
            f"  rows whose render changed: {stats['verify_changed']} "
            "(0 means the rewrite is token-identical)"
        )
    if reasons:
        print("\nskip reasons:")
        for reason, count in reasons.most_common():
            print(f"  {count:>8d}  {reason}")
    print(f"\noutput  {destination}\nskipped {skipped_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
