#!/usr/bin/env python3
"""Convert conversation JSONL into SpecForge preformatted ``text`` JSONL.

Rendering uses the target tokenizer's own chat template, matching SpecForge's
non-preformatted preprocessing path. Assistant ``reasoning_content`` and
``tool_calls`` are sanitized by the same parser classes used for training, and
top-level tool schemas are passed to ``apply_chat_template``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Optional

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specforge.data.parse import (  # noqa: E402
    GeneralParser,
    GLMParser,
    HarmonyParser,
    ThinkingParser,
)
from specforge.data.template import TEMPLATE_REGISTRY  # noqa: E402
from specforge.utils import load_tokenizer  # noqa: E402


PARSER_TYPES = {
    "general": GeneralParser,
    "thinking": ThinkingParser,
    "glm": GLMParser,
    "openai-harmony": HarmonyParser,
}
DEFAULT_NUM_WORKERS = min(8, os.cpu_count() or 1)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", required=True, type=Path)
    parser.add_argument("--output-path", required=True, type=Path)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--chat-template", default="qwen3.5")
    parser.add_argument("--conversations-key", default="conversations")
    parser.add_argument(
        "--limit",
        type=positive_int,
        help="Convert at most this many successfully rendered rows",
    )
    parser.add_argument(
        "--keep-source-fields",
        action="store_true",
        help="Keep conversations and tools beside the rendered text for auditing",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file",
    )
    parser.add_argument(
        "--num-workers",
        type=positive_int,
        default=DEFAULT_NUM_WORKERS,
        help=f"Conversation rendering threads (default: {DEFAULT_NUM_WORKERS})",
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


def build_parser(tokenizer, template_name: str):
    try:
        template = TEMPLATE_REGISTRY.get(template_name)
    except KeyError as exc:
        available = ", ".join(TEMPLATE_REGISTRY.get_all_template_names())
        raise ValueError(
            f"unknown chat template {template_name!r}; available: {available}"
        ) from exc
    parser_class = PARSER_TYPES.get(template.parser_type)
    if parser_class is None:
        raise ValueError(f"unsupported parser type {template.parser_type!r}")
    return parser_class(tokenizer, template)


def parse_tools(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("top-level 'tools' must be a list or a JSON-encoded list")
    if any(not isinstance(tool, dict) for tool in value):
        raise ValueError("every top-level tool must be a JSON object")
    return value


def prepare_source_conversation(conversation: Any) -> tuple[list[dict[str, Any]], int]:
    """Mirror safe_conversations_generator's Arrow-compatible cleanup."""

    if not isinstance(conversation, list) or not conversation:
        raise ValueError("conversations must be a non-empty list")

    cleaned = []
    dropped = 0
    for message in conversation:
        if not isinstance(message, dict):
            dropped += 1
            continue
        cleaned.append(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, dict))
                else value
                for key, value in message.items()
            }
        )

    if not cleaned:
        raise ValueError("conversations contains no JSON-object messages")
    return cleaned, dropped


def prepare_general_messages(parser, conversation: list[dict[str, Any]]):
    """Mirror GeneralParser.parse before it calls apply_chat_template."""

    normalized = [parser._normalize_message(message) for message in conversation]
    messages: list[dict[str, Any]] = []
    dropped = 0

    if normalized and normalized[0]["role"] == "system":
        messages.append({"role": "system", "content": normalized[0]["content"]})
        normalized = normalized[1:]
    elif parser.system_prompt:
        messages.append({"role": "system", "content": parser.system_prompt})

    while normalized and normalized[0]["role"] != "user":
        normalized = normalized[1:]
        dropped += 1

    for index, sentence in enumerate(normalized):
        role = sentence["role"]
        if index == 0 and role != "user":
            dropped += len(normalized) - index
            break
        if index > 0:
            previous_role = normalized[index - 1]["role"]
            if role == "tool" and previous_role not in ("assistant", "tool"):
                dropped += len(normalized) - index
                break
            if role == "assistant" and previous_role not in ("user", "tool"):
                dropped += len(normalized) - index
                break
        messages.append(parser._sanitize_message(sentence))

    if not any(message.get("role") == "user" for message in messages):
        raise ValueError("conversation contains no usable user message")
    return messages, dropped


def render_fallback(parser, messages: list[dict[str, Any]]) -> str:
    """Match GeneralParser's fallback for tokenizers without a chat template."""

    parts = []
    bos_token = getattr(parser.tokenizer, "bos_token", None)
    if bos_token:
        parts.append(bos_token)

    for message in messages:
        role = message["role"]
        if role == "system":
            parts.append(message["content"])
        elif role == "user":
            parts.append(
                f"{parser.chat_template.user_header or ''}{message['content']}"
            )
        elif role == "assistant":
            parts.append(
                f"{parser.chat_template.assistant_header or ''}"
                f"{message['content']}"
                f"{parser.chat_template.end_of_turn_token or ''}"
            )
    return "".join(parts)


def render_harmony(parser: HarmonyParser, conversation: list[dict[str, Any]]) -> str:
    prompt_text = ""
    for index, message in enumerate(conversation):
        if not isinstance(message, dict):
            raise ValueError(f"conversation message {index} is not an object")
        role = message.get("role", message.get("from", ""))
        content = message.get("content", message.get("value", ""))
        if index == 0 and role not in ("system", "assistant_reasoning_effort"):
            prompt_text = parser.build_single_turn_prompt(
                prompt_text,
                "assistant_reasoning_effort",
                parser.default_reasoning_level,
            )
        prompt_text = parser.build_single_turn_prompt(prompt_text, role, content)
    return prompt_text


def render_record(parser, conversation: Any, tools_value: Any) -> tuple[str, int]:
    conversation, source_dropped = prepare_source_conversation(conversation)

    if isinstance(parser, HarmonyParser):
        return render_harmony(parser, conversation), source_dropped

    messages, dropped = prepare_general_messages(parser, conversation)
    tools = parse_tools(tools_value)
    kwargs: dict[str, Any] = {}
    if isinstance(parser, ThinkingParser) and parser.chat_template.enable_thinking:
        kwargs["enable_thinking"] = True
    try:
        text = parser.apply_chat_template(messages, tool=tools, **kwargs)
    except (TypeError, ValueError):
        text = render_fallback(parser, messages)
    if not isinstance(text, str) or not text:
        raise ValueError("tokenizer chat template returned empty/non-string text")
    return text, source_dropped + dropped


def output_record(
    row: dict[str, Any],
    *,
    text: str,
    conversations_key: str,
    keep_source_fields: bool,
) -> dict[str, Any]:
    if keep_source_fields:
        result = dict(row)
    else:
        result = {
            key: value
            for key, value in row.items()
            if key not in (conversations_key, "tools", "text")
        }
    result["text"] = text
    return result


def convert_line(
    item: tuple[int, bytes],
    *,
    parser,
    conversations_key: str,
    keep_source_fields: bool,
) -> tuple[str, int, Optional[str], int]:
    """Convert one input line and return status, byte count, payload, dropped."""

    line_number, line = item
    size = len(line)
    if not line.strip():
        return "blank", size, None, 0
    try:
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("JSON root is not an object")
        text, dropped = render_record(
            parser,
            row.get(conversations_key),
            row.get("tools"),
        )
        result = output_record(
            row,
            text=text,
            conversations_key=conversations_key,
            keep_source_fields=keep_source_fields,
        )
        payload = json.dumps(
            result,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError, ValueError) as exc:
        return "error", size, f"WARNING line {line_number}: skipped: {exc}", 0
    return "converted", size, payload, dropped


def main() -> int:
    args = parse_args()
    source = args.input_path.expanduser().resolve()
    destination = args.output_path.expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"input is not a file: {source}")
    if source == destination:
        raise SystemExit("input and output paths must be different")
    if destination.exists() and not args.overwrite:
        raise SystemExit(f"output already exists: {destination}; pass --overwrite")

    tokenizer = load_tokenizer(
        args.tokenizer_path,
        trust_remote_code=args.trust_remote_code,
    )
    try:
        parser = build_parser(tokenizer, args.chat_template)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    converted = skipped = dropped_messages = 0
    temporary_path = None
    try:
        descriptor, raw_temporary_path = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )
        os.close(descriptor)
        temporary_path = Path(raw_temporary_path)
        worker = partial(
            convert_line,
            parser=parser,
            conversations_key=args.conversations_key,
            keep_source_fields=args.keep_source_fields,
        )
        with source.open("rb") as input_stream, temporary_path.open(
            "w", encoding="utf-8"
        ) as output_stream, ThreadPoolExecutor(
            max_workers=args.num_workers
        ) as executor, tqdm(
            total=None if args.limit is not None else source.stat().st_size,
            desc="Converting JSONL",
            unit="B",
            unit_scale=True,
            disable=args.no_progress,
        ) as progress:
            numbered_lines = enumerate(input_stream, 1)
            while args.limit is None or converted < args.limit:
                batch_size = args.chunk_size
                if args.limit is not None:
                    batch_size = min(batch_size, args.limit - converted)
                batch = list(islice(numbered_lines, batch_size))
                if not batch:
                    break

                for status, size, payload, dropped in executor.map(worker, batch):
                    progress.update(size)
                    if status == "blank":
                        continue
                    if status == "error":
                        skipped += 1
                        tqdm.write(payload or "WARNING: skipped row", file=sys.stderr)
                        continue

                    output_stream.write(f"{payload}\n")
                    converted += 1
                    dropped_messages += dropped
                    if args.limit is not None and converted >= args.limit:
                        break

        if converted == 0:
            raise SystemExit("no rows were converted; output was not written")
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Converted rows : {converted:,}")
    print(f"Skipped rows   : {skipped:,}")
    print(f"Dropped messages during SpecForge-compatible normalization: {dropped_messages:,}")
    print(f"Output         : {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
