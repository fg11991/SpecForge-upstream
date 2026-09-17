"""Turn domain SFT conversations into a DeepSeek-V4 ``/v1/completions`` test set.

Every source record contributes at most one sample: its last assistant turn is
the generation target, and the prompt is everything before it, rendered to one
string the way vLLM renders a DeepSeek-V4 chat request. The benchmark sends that
string to ``/v1/completions`` verbatim.

Encoding
    DeepSeek-V4 checkpoints ship no Jinja chat template. vLLM's
    ``--tokenizer-mode deepseek_v4`` renders chat requests with
    ``vllm/tokenizers/deepseek_v4_encoding.py::encode_messages``, which SpecForge
    vendors verbatim as ``specforge/data/encoding_dsv4.py``. This script calls
    that ``encode_messages`` and reproduces the request handling around it:
    ``vllm/tokenizers/deepseek_v4.py::apply_chat_template`` (thinking switch,
    reasoning-effort mapping, tools placement) and
    ``ChatCompletionRequest.build_chat_params`` plus the server's
    ``--default-chat-template-kwargs`` (how ``default`` resolves).

    The vendored encoder matches the official DeepSeek-V4-Flash-0731
    ``encoding/encoding_dsv4.py`` on all four official fixtures. Two request-side
    choices differ from that reference and are selectable:
      * ``--tools-placement``: vLLM opens a separate tool-only system message in
        front of the system prompt; the official example attaches the tools to
        the existing system message.
      * ``--effort-semantics``: vLLM 0.27 maps high→no prefix and max/xhigh→the
        "Absolute maximum" prefix; the 0731 encoder has low→none,
        high→"Absolute maximum", max→"Beyond maximum". With no reasoning effort
        (the default) both render identically.

Modes
    ``thinking``     request ``{"thinking": true}``   → prompt ends ``<｜Assistant｜><think>``
    ``no_thinking``  request ``{"thinking": false}``  → prompt ends ``<｜Assistant｜></think>``
    ``default``      a request with no thinking switch, resolved against
                     ``--server-default-chat-template-kwargs`` and
                     ``--reasoning-effort`` exactly as vLLM does. With neither,
                     vLLM renders chat mode, so ``default`` then equals
                     ``no_thinking``; the output file name carries the resolved
                     mode (``default-chat`` / ``default-thinking``).
    ``both``         ``thinking`` and ``no_thinking`` from the same sampled rows.

    A Qwen-style ``/think`` or ``/no_think`` in the data is plain text to
    DeepSeek-V4: neither vLLM nor the encoder reads it. It is kept by default
    and counted in the report (``--qwen-think-switch strip`` removes it).
    Historical reasoning follows the encoder: chat mode never renders it;
    thinking mode keeps it only after the last user turn unless tools are
    declared, in which case every turn keeps it (``drop_thinking`` rule).

Target length
    ``target_tokens = len(tok(reasoning)) + len(tok(content)) +
    len(tok(DSML tool-call block))``, each encoded without special tokens, so
    the ``</think>`` and EOS delimiters are not counted. A record is kept only
    when ``target_tokens > --min-target-tokens`` (default 100). The count is the
    same for every mode, so ``both`` samples one set of rows.

Prompt length
    ``prompt_tokens`` is what ``/v1/completions`` tokenizes:
    ``tok(prompt, add_special_tokens=<--completions-add-special-tokens>)``.
    The encoder writes the BOS text itself; ``--bos auto`` removes that text
    when the tokenizer would add a BOS on its own, so the server sees exactly
    one BOS either way (checked on every sample).

Example:

    python scripts/build_dsv4_completion_testset.py \
        --tokenizer-path /sharenfs/DeepSeek-V4-Flash-0731-w8a8/ \
        --output-dir /opt/w00958190/0911_tele_data/dsv4_completion_testset \
        --include-historical-general --mode both --workers 128
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specforge.data import encoding_dsv4 as enc  # noqa: E402

LOG = logging.getLogger("dsv4_completion_testset")

DEFAULT_DOMAIN_ROOTS = (
    "/opt/w00958190/0911_tele_data/SFT_Data_R27/Qwen数据/入模型数据/L1-领域能力/",
)
DEFAULT_GENERAL_ROOT = "/opt/w00958190/0911_tele_data/HuaMountain-SFT/质检后数据_0904/"

MODE_CHOICES = ("default", "thinking", "no_thinking", "both")
EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Official DeepSeek-V4-Flash-0731 encoding/encoding_dsv4.py REASONING_EFFORT_PROMPTS.
# "high" is the same text as the vendored encoder's REASONING_EFFORT_MAX.
OFFICIAL_0731_EFFORT_PROMPTS = {
    "low": "",
    "high": enc.REASONING_EFFORT_MAX,
    "max": (
        "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
        "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n"
        "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n"
    ),
}

# Qwen2.5 / Qwen3 chat templates render request tools into the system prompt
# with exactly this text.
QWEN_TOOLS_SECTION = re.compile(
    r"(?:\n\n)?# Tools\n\nYou may call one or more functions to assist with the user query\.\n\n"
    r"You are provided with function signatures within <tools></tools> XML tags:\n"
    r"<tools>\n(?P<body>.*?)\n</tools>\n\n"
    r"For each function call, return a json object with function name and arguments within "
    r"<tool_call></tool_call> XML tags:\n<tool_call>\n"
    r"\{\"name\": <function-name>, \"arguments\": <args-json-object>\}\n</tool_call>",
    re.S,
)
TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
TOOL_RESPONSE_ONLY = re.compile(r"\s*(?:<tool_response>.*?</tool_response>\s*)+", re.S)
TOOL_RESPONSE_BLOCK = re.compile(r"<tool_response>(.*?)</tool_response>", re.S)
QWEN_SWITCH = re.compile(r"(?<![\w/])/(?:no_)?think(?![\w])")

ROLE_ALIASES = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "tool": "tool",
}


class RecordRejected(Exception):
    """A record that cannot become a sample; ``reason`` is the report key."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


# ============================================================
# Tokenizer
# ============================================================


class Tokenizer:
    """The target tokenizer, safe to share across threads.

    Encoding goes through the Rust ``tokenizers`` object, which never mutates
    state here and releases the GIL; its ids equal ``PreTrainedTokenizerFast
    .encode`` (checked in ``self_check``).
    """

    def __init__(self, path: str, trust_remote_code: bool = False):
        from transformers import AutoTokenizer, PreTrainedTokenizerFast

        try:
            self.hf = AutoTokenizer.from_pretrained(
                path, trust_remote_code=trust_remote_code
            )
        except Exception as exc:  # e.g. an unknown model_type in config.json
            LOG.warning("AutoTokenizer failed (%s); using PreTrainedTokenizerFast", exc)
            self.hf = PreTrainedTokenizerFast.from_pretrained(path)
        self.backend = getattr(self.hf, "backend_tokenizer", None)
        self._lock = threading.Lock()
        self.name = f"{type(self.hf).__name__}({path})"

    def encode_batch(self, texts: Sequence[str], add_special_tokens: bool) -> List[List[int]]:
        if not texts:
            return []
        if self.backend is not None:
            return [
                e.ids
                for e in self.backend.encode_batch(
                    list(texts), add_special_tokens=add_special_tokens
                )
            ]
        with self._lock:
            return [
                self.hf.encode(t, add_special_tokens=add_special_tokens) for t in texts
            ]

    def token_id(self, token: str) -> Optional[int]:
        ids = self.encode_batch([token], add_special_tokens=False)[0]
        return ids[0] if len(ids) == 1 else None

    def self_check(self, samples: Sequence[str]) -> None:
        for flag in (False, True):
            ours = self.encode_batch(samples, add_special_tokens=flag)
            ref = [self.hf.encode(s, add_special_tokens=flag) for s in samples]
            if ours != ref:
                raise SystemExit(
                    "tokenizer self-check failed: backend ids differ from "
                    f"{type(self.hf).__name__}.encode(add_special_tokens={flag})"
                )


# ============================================================
# Record normalization (source row -> vLLM-parsed request messages)
# ============================================================


def _text_content(content: Any, role: str, stats: Counter) -> str:
    """Flatten content the way vLLM's ``content_format="string"`` does."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                raise RecordRejected("bad_content_part", f"{role}: {type(part).__name__}")
            ptype = part.get("type", "text")
            if ptype == "text":
                texts.append(part.get("text") or "")
            elif ptype in ("image", "image_url", "input_image", "video", "audio"):
                raise RecordRejected("has_multimodal_content", f"{role}: {ptype}")
            else:
                raise RecordRejected("bad_content_part", f"{role}: {ptype}")
        stats["content_list_flattened"] += 1
        return "\n".join(texts)
    if isinstance(content, dict) and role == "tool":
        stats["tool_content_json_dumped"] += 1
        return json.dumps(content, ensure_ascii=False)
    raise RecordRejected("bad_content", f"{role}: {type(content).__name__}")


def normalize_tools(raw: Any) -> List[Dict[str, Any]]:
    """Return OpenAI-format tools; raise ``RecordRejected`` on anything else."""
    if raw is None or raw == "" or raw == []:
        return []
    try:
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            raise ValueError(type(raw).__name__)
        tools = []
        for tool in raw:
            if isinstance(tool, str):
                tool = json.loads(tool)
            if not isinstance(tool, dict):
                raise ValueError(f"tool entry {type(tool).__name__}")
            if isinstance(tool.get("function"), dict):
                if tool.get("type", "function") != "function":
                    raise ValueError(f"tool type {tool.get('type')!r}")
                function = tool["function"]
            elif isinstance(tool.get("name"), str):
                function = tool
            else:
                raise ValueError("tool without function/name")
            if not isinstance(function.get("name"), str) or not function["name"]:
                raise ValueError("tool without name")
            tools.append({"type": "function", "function": function})
        return tools
    except (ValueError, TypeError) as exc:
        raise RecordRejected("bad_tools_definition", str(exc)) from None


def _parse_arguments(name: str, arguments: Any) -> Dict[str, Any]:
    # vLLM _postprocess_messages: empty → {}, JSON text → parsed object.
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            raise RecordRejected("bad_tool_call_arguments", f"{name}: not JSON") from None
        if arguments is None:
            return {}
    if not isinstance(arguments, dict):
        # The DSML encoder renders one parameter per object key.
        raise RecordRejected(
            "bad_tool_call_arguments", f"{name}: {type(arguments).__name__}, not an object"
        )
    return arguments


def normalize_tool_calls(raw: Any) -> List[Dict[str, Any]]:
    if raw is None or raw == "" or raw == []:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raise RecordRejected("bad_tool_calls", "tool_calls is not JSON") from None
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        raise RecordRejected("bad_tool_calls", type(raw).__name__)
    calls = []
    for i, call in enumerate(raw):
        if not isinstance(call, dict):
            raise RecordRejected("bad_tool_calls", f"entry {type(call).__name__}")
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        if call.get("type", "function") != "function":
            raise RecordRejected("bad_tool_calls", f"type {call.get('type')!r}")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise RecordRejected("bad_tool_calls", "call without name")
        arguments = function.get("arguments", function.get("parameters"))
        calls.append(
            {
                "id": call.get("id") or f"call_{i}",
                "type": "function",
                "function": {"name": name, "arguments": _parse_arguments(name, arguments)},
            }
        )
    return calls


def split_inline_think(content: str) -> Tuple[Optional[str], str]:
    """Split ``<think>...</think>`` off an assistant content string.

    Same split as the Qwen3 chat template, but refuses the shapes where that
    split would silently lose text.
    """
    if "<think>" not in content and "</think>" not in content:
        return None, content
    if content.count("</think>") != 1 or content.count("<think>") > 1:
        raise RecordRejected("bad_inline_think", "more than one think block")
    head, tail = content.split("</think>")
    if "<think>" in head:
        before, reasoning = head.split("<think>")
        if before.strip():
            raise RecordRejected("bad_inline_think", "text before <think>")
    else:
        reasoning = head
    return reasoning.strip("\n"), tail.lstrip("\n")


def split_inline_tool_calls(content: str) -> Tuple[List[Dict[str, Any]], str]:
    """Turn Hermes/Qwen ``<tool_call>{json}</tool_call>`` blocks into tool calls."""
    blocks = TOOL_CALL_BLOCK.findall(content)
    if not blocks:
        if "<tool_call>" in content or "</tool_call>" in content:
            raise RecordRejected("bad_inline_tool_call", "unbalanced <tool_call>")
        return [], content
    raw = []
    for block in blocks:
        try:
            call = json.loads(block.strip())
        except json.JSONDecodeError:
            raise RecordRejected("bad_inline_tool_call", block.strip()[:80]) from None
        if not isinstance(call, dict):
            raise RecordRejected("bad_inline_tool_call", "block is not an object")
        raw.append(call)
    rest = TOOL_CALL_BLOCK.sub("", content)
    if "<tool_call>" in rest or "</tool_call>" in rest:
        raise RecordRejected("bad_inline_tool_call", "unbalanced <tool_call>")
    return normalize_tool_calls(raw), rest.strip()


def extract_system_tools(content: str, stats: Counter) -> Tuple[List[Dict[str, Any]], str]:
    match = QWEN_TOOLS_SECTION.search(content)
    if not match:
        if "<tools>" in content:
            stats["system_tools_text_unrecognized_kept"] += 1
        return [], content
    try:
        lines = [line for line in match.group("body").split("\n") if line.strip()]
        tools = normalize_tools([json.loads(line) for line in lines])
    except (json.JSONDecodeError, RecordRejected):
        stats["system_tools_text_unparsed_kept"] += 1
        return [], content
    stats["system_tools_text_extracted"] += 1
    return tools, content[: match.start()] + content[match.end():]


@dataclass
class Sample:
    history: List[Dict[str, Any]]
    target: Dict[str, Any]
    tools: List[Dict[str, Any]]
    info: Dict[str, Any] = field(default_factory=dict)


def normalize_record(record: Any, opts: argparse.Namespace, stats: Counter) -> Sample:
    """Map a source row to vLLM-parsed messages: history, target and tools.

    Conversions are explicit and counted in ``stats``; anything that would
    otherwise lose tool or reasoning information rejects the row.
    """
    if not isinstance(record, dict):
        raise RecordRejected("record_not_object")
    raw_messages = record.get("messages")
    if raw_messages is None:
        raw_messages = record.get("conversations")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise RecordRejected("no_messages")
    images = record.get("images")
    if images:
        raise RecordRejected("has_images")
    for key in ("videos", "audios"):
        if record.get(key):
            raise RecordRejected("has_multimodal_content", key)

    record_tools = normalize_tools(record.get("tools"))
    system_tools: List[Dict[str, Any]] = []
    messages: List[Dict[str, Any]] = []

    for raw in raw_messages:
        if not isinstance(raw, dict):
            raise RecordRejected("message_not_object")
        role_raw = raw.get("role", raw.get("from"))
        role = ROLE_ALIASES.get(role_raw)
        if role is None:
            raise RecordRejected("unsupported_role", str(role_raw))
        content = _text_content(
            raw["content"] if "content" in raw else raw.get("value"), role, stats
        )

        if role == "system":
            if messages:
                raise RecordRejected("system_not_leading")
            if raw.get("tools"):
                system_tools = normalize_tools(raw.get("tools"))
            if opts.system_tools_text == "extract":
                text_tools, content = extract_system_tools(content, stats)
                if text_tools:
                    if system_tools and system_tools != text_tools:
                        raise RecordRejected("tools_conflict", "system tools field vs text")
                    system_tools = text_tools
            messages.append({"role": "system", "content": content})

        elif role == "user":
            if TOOL_RESPONSE_ONLY.fullmatch(content) and messages and (
                messages[-1]["role"] == "tool"
                or (messages[-1]["role"] == "assistant" and messages[-1].get("tool_calls"))
            ):
                # Qwen renders tool results as a user turn of <tool_response> blocks.
                for block in TOOL_RESPONSE_BLOCK.findall(content):
                    messages.append({"role": "tool", "content": block.strip("\n")})
                stats["user_tool_response_to_tool"] += 1
                continue
            if "<tool_response>" in content:
                stats["user_tool_response_text_kept"] += 1
            messages.append({"role": "user", "content": content})

        elif role == "assistant":
            reasoning = raw.get("reasoning")
            if reasoning is None and raw.get("reasoning_content") is not None:
                reasoning = raw["reasoning_content"]  # vLLM renames it the same way
                stats["reasoning_content_renamed"] += 1
            if reasoning is not None and not isinstance(reasoning, str):
                raise RecordRejected("bad_reasoning", type(reasoning).__name__)
            inline_reasoning, content = split_inline_think(content)
            if inline_reasoning is not None:
                stats["inline_think_extracted"] += 1
                if reasoning and inline_reasoning and reasoning.strip() != inline_reasoning.strip():
                    raise RecordRejected("reasoning_conflict", "field vs inline <think>")
                reasoning = reasoning or inline_reasoning
            tool_calls = normalize_tool_calls(raw.get("tool_calls"))
            if raw.get("function_call"):
                if tool_calls:
                    raise RecordRejected("tool_calls_conflict", "tool_calls vs function_call")
                tool_calls = normalize_tool_calls([raw["function_call"]])
                stats["function_call_converted"] += 1
            inline_calls, content = split_inline_tool_calls(content)
            if inline_calls:
                if tool_calls:
                    raise RecordRejected("tool_calls_conflict", "field vs inline <tool_call>")
                tool_calls = inline_calls
                stats["inline_tool_call_converted"] += 1
            message: Dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                message["tool_calls"] = tool_calls
            if reasoning:
                message["reasoning"] = reasoning
            messages.append(message)

        else:  # tool
            message = {"role": "tool", "content": content}
            if raw.get("tool_call_id"):
                message["tool_call_id"] = str(raw["tool_call_id"])
            messages.append(message)

    target_index = max(
        (i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1
    )
    if target_index < 0:
        raise RecordRejected("no_assistant")
    history, target = messages[:target_index], messages[target_index]
    trailing = len(messages) - target_index - 1

    if not any(m["role"] == "user" for m in history):
        raise RecordRejected("no_user_before_target")
    if history[-1]["role"] not in ("user", "tool"):
        raise RecordRejected("history_ends_with_" + history[-1]["role"])
    if not (target["content"].strip() or target.get("reasoning") or target.get("tool_calls")):
        raise RecordRejected("empty_target")

    if record_tools and system_tools and record_tools != system_tools:
        raise RecordRejected("tools_conflict", "record tools vs system tools")
    tools = record_tools or system_tools

    # Tool-result linkage is kept as data; report what cannot be linked.
    call_ids: set = set()
    orphan_tool = unmatched_id = 0
    for i, m in enumerate(history):
        if m["role"] == "assistant":
            call_ids = {c["id"] for c in m.get("tool_calls", [])}
        elif m["role"] == "tool":
            if i == 0 or history[i - 1]["role"] not in ("assistant", "tool") or (
                history[i - 1]["role"] == "assistant" and not history[i - 1].get("tool_calls")
            ):
                orphan_tool += 1
            if m.get("tool_call_id") and m["tool_call_id"] not in call_ids:
                unmatched_id += 1

    switch_hits = 0
    for m in history:
        if m["role"] in ("user", "system") and QWEN_SWITCH.search(m["content"]):
            switch_hits += 1
            if opts.qwen_think_switch == "strip":
                m["content"] = QWEN_SWITCH.sub("", m["content"]).strip()

    history_calls = sum(len(m.get("tool_calls", [])) for m in history)
    info = {
        "raw_message_count": len(raw_messages),
        "history_messages": len(history),
        "history_messages_no_system": sum(m["role"] != "system" for m in history),
        "history_user_turns": sum(m["role"] == "user" for m in history),
        "history_assistant_turns": sum(m["role"] == "assistant" for m in history),
        "history_tool_messages": sum(m["role"] == "tool" for m in history),
        "history_tool_calls": history_calls,
        "history_reasoning_turns": sum(bool(m.get("reasoning")) for m in history),
        "has_tools_definition": bool(tools),
        "target_has_tool_calls": bool(target.get("tool_calls")),
        "target_has_reasoning": bool(target.get("reasoning")),
        "trailing_messages_dropped": trailing,
        "orphan_tool_messages": orphan_tool,
        "unmatched_tool_call_ids": unmatched_id,
        "qwen_think_switch_messages": switch_hits,
    }
    return Sample(history=history, target=target, tools=tools, info=info)


# ============================================================
# Rendering (vllm/tokenizers/deepseek_v4.py::apply_chat_template)
# ============================================================


@dataclass(frozen=True)
class RenderConfig:
    label: str  # output mode label
    thinking_mode: str  # "chat" | "thinking", as the encoder receives it
    drop_thinking: bool
    vllm_effort: Optional[str]  # effort passed to the vendored encoder
    effort_prefix: str  # prompt prefix under --effort-semantics official-0731
    tools_placement: str
    strip_bos: bool


def resolve_request(
    request_kwargs: Dict[str, Any],
    reasoning_effort: Optional[str],
    server_defaults: Dict[str, Any],
) -> Tuple[str, Optional[str], bool, Optional[str]]:
    """Return (thinking_mode, vllm effort, drop_thinking, requested effort).

    ``ChatCompletionRequest.build_chat_params`` → ``ChatParams.with_defaults``
    → ``_DeepseekV4Tokenizer.apply_chat_template``.
    """
    extra: Dict[str, Any] = {"reasoning_effort": reasoning_effort}
    if reasoning_effort is not None and "enable_thinking" not in request_kwargs:
        extra["enable_thinking"] = reasoning_effort != "none"

    def merge(defaults: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
        return {**defaults, **{k: v for k, v in overrides.items() if v not in (None, "auto")}}

    kwargs = merge(server_defaults, merge(request_kwargs, extra))
    thinking = kwargs.get("thinking", False) or kwargs.get("enable_thinking", False)
    thinking_mode = "thinking" if thinking else "chat"
    effort = kwargs.get("reasoning_effort")
    requested = effort if isinstance(effort, str) else None
    if not isinstance(effort, str):
        effort = None
    elif effort == "none":
        thinking_mode, effort = "chat", None
    elif effort in ("max", "xhigh"):
        effort = "max"
    else:
        effort = "high"
    return thinking_mode, effort, kwargs.get("drop_thinking", True), requested


def official_effort_prefix(requested: Optional[str]) -> str:
    if requested is None or requested in ("none", "minimal", "low", "medium"):
        level = "low"
    elif requested in ("high", "xhigh"):
        level = "high"
    else:
        level = "max"
    return OFFICIAL_0731_EFFORT_PROMPTS[level]


def build_render_configs(opts: argparse.Namespace, strip_bos: bool) -> List[RenderConfig]:
    server_defaults = json.loads(opts.server_default_chat_template_kwargs or "{}")
    if not isinstance(server_defaults, dict):
        raise SystemExit("--server-default-chat-template-kwargs must be a JSON object")
    extra = {} if opts.keep_history_thinking is None else {
        "drop_thinking": not opts.keep_history_thinking
    }
    wanted = {
        "default": ["default"],
        "thinking": ["thinking"],
        "no_thinking": ["no_thinking"],
        "both": ["thinking", "no_thinking"],
    }[opts.mode]
    configs = []
    for mode in wanted:
        request = dict(extra)
        if mode != "default":
            on = mode == "thinking"
            request.update({"thinking": on, "enable_thinking": on})
        thinking_mode, effort, drop, requested = resolve_request(
            request, opts.reasoning_effort, server_defaults
        )
        if mode == "thinking" and thinking_mode != "thinking":
            raise SystemExit("thinking mode with reasoning_effort=none renders chat mode")
        label = mode if mode != "default" else f"default-{thinking_mode}"
        prefix = ""
        if opts.effort_semantics == "official-0731" and thinking_mode == "thinking":
            prefix, effort = official_effort_prefix(requested), None
        configs.append(
            RenderConfig(
                label=label,
                thinking_mode=thinking_mode,
                drop_thinking=bool(drop),
                vllm_effort=effort if thinking_mode == "thinking" else None,
                effort_prefix=prefix,
                tools_placement=opts.tools_placement,
                strip_bos=strip_bos,
            )
        )
    return configs


def request_messages(sample: Sample, placement: str, with_target: bool) -> List[Dict[str, Any]]:
    messages = copy.deepcopy(sample.history)
    if with_target:
        messages.append(copy.deepcopy(sample.target))
    if sample.tools:
        tools = copy.deepcopy(sample.tools)
        if placement == "vllm":
            messages.insert(0, {"role": "system", "tools": tools})
        elif messages[0]["role"] == "system":
            messages[0]["tools"] = tools
        else:
            messages.insert(0, {"role": "system", "content": "", "tools": tools})
    return messages


def encode(messages: List[Dict[str, Any]], cfg: RenderConfig) -> str:
    text = enc.encode_messages(
        messages,
        thinking_mode=cfg.thinking_mode,
        drop_thinking=cfg.drop_thinking,
        reasoning_effort=cfg.vllm_effort,
    )
    assert text.startswith(enc.bos_token)
    if cfg.effort_prefix:
        text = enc.bos_token + cfg.effort_prefix + text[len(enc.bos_token):]
    return text


def render_prompt(sample: Sample, cfg: RenderConfig) -> Tuple[str, str]:
    """Return (prompt sent to /v1/completions, target continuation).

    The prompt is checked to be exactly the full conversation's rendering with
    the target turn removed, so it cannot contain the answer.
    """
    prompt = encode(request_messages(sample, cfg.tools_placement, False), cfg)
    full = encode(request_messages(sample, cfg.tools_placement, True), cfg)
    if not full.startswith(prompt):
        raise RecordRejected("prompt_not_prefix_of_full_render", cfg.label)
    continuation = full[len(prompt):]
    tail = enc.ASSISTANT_SP_TOKEN + (
        enc.thinking_start_token if cfg.thinking_mode == "thinking" else enc.thinking_end_token
    )
    if not prompt.endswith(tail):
        raise RecordRejected("prompt_bad_generation_tail", cfg.label)
    if not continuation.endswith(enc.eos_token):
        raise RecordRejected("continuation_without_eos", cfg.label)
    if cfg.strip_bos:
        prompt = prompt[len(enc.bos_token):]
    return prompt, continuation


def target_parts(target: Dict[str, Any]) -> Tuple[str, str, str]:
    calls = ""
    if target.get("tool_calls"):
        rendered = enc.render_message(
            0,
            [{"role": "assistant", "content": "", "tool_calls": target["tool_calls"]}],
            thinking_mode="chat",
        )
        calls = rendered[: -len(enc.eos_token)]
    return target.get("reasoning") or "", target["content"], calls


# ============================================================
# Per-file processing
# ============================================================


@dataclass
class SourceFile:
    root_label: str
    root: Path
    path: Path

    @property
    def category(self) -> str:
        return self.path.relative_to(self.root).as_posix()


@dataclass
class FileResult:
    source: SourceFile
    records: int = 0
    candidates: int = 0
    eligible: int = 0
    samples: List[Dict[str, Any]] = field(default_factory=list)
    reasons: Counter = field(default_factory=Counter)
    conversions: Counter = field(default_factory=Counter)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    fatal: Optional[str] = None


def iter_records(path: Path) -> Iterator[Tuple[str, Any]]:
    """Yield (locator, parsed-or-exception) for each record."""
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as f:
            text = f.read()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None  # a .json file holding JSON lines
        if isinstance(data, list):
            for i, item in enumerate(data, 1):
                yield f"I{i}", item
            return
        if isinstance(data, dict):
            yield "I1", data
            return
        lines = text.splitlines()
    else:
        with path.open("r", encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield f"L{number}", json.loads(line)
        except json.JSONDecodeError as exc:
            yield f"L{number}", exc


def process_file(
    source: SourceFile,
    opts: argparse.Namespace,
    tok: Tokenizer,
    configs: Sequence[RenderConfig],
) -> FileResult:
    result = FileResult(source=source)
    try:
        _process_file(result, opts, tok, configs)
    except Exception as exc:  # never let one file stop the run
        result.fatal = f"{type(exc).__name__}: {exc}"
        result.samples = []
        result.errors.append(
            {"file": str(source.path), "locator": None, "reason": "file_error", "detail": result.fatal}
        )
    return result


def _reject(result: FileResult, locator: str, reason: str, detail: str, log: bool) -> None:
    result.reasons[reason] += 1
    if log:
        result.errors.append(
            {"file": str(result.source.path), "locator": locator, "reason": reason, "detail": detail}
        )


def _process_file(result, opts, tok, configs) -> None:
    source = result.source
    candidates: List[Tuple[str, Sample]] = []
    for locator, record in iter_records(source.path):
        result.records += 1
        if isinstance(record, Exception):
            _reject(result, locator, "json_decode_error", str(record), True)
            continue
        try:
            sample = normalize_record(record, opts, result.conversions)
            for cfg in configs:  # render once now so sampling only sees usable rows
                render_prompt(sample, cfg)
        except RecordRejected as exc:
            quiet = exc.reason in ("no_assistant", "has_images")
            _reject(result, locator, exc.reason, exc.detail, not quiet)
            continue
        except Exception as exc:
            _reject(result, locator, "encode_error", f"{type(exc).__name__}: {exc}", True)
            continue
        candidates.append((locator, sample))
    result.candidates = len(candidates)

    # Target length, the same for every mode.
    texts = []
    for _, sample in candidates:
        texts.extend(target_parts(sample.target))
    ids = []
    for start in range(0, len(texts), opts.tokenize_batch_size):
        ids.extend(tok.encode_batch(texts[start:start + opts.tokenize_batch_size], False))
    eligible = []
    for i, (locator, sample) in enumerate(candidates):
        lengths = [len(x) for x in ids[3 * i:3 * i + 3]]
        sample.info["target_tokens"] = sum(lengths)
        sample.info["target_reasoning_tokens"], sample.info["target_content_tokens"], \
            sample.info["target_tool_call_tokens"] = lengths
        if sum(lengths) <= opts.min_target_tokens:
            _reject(result, locator, f"target_tokens_le_{opts.min_target_tokens}", "", False)
            continue
        eligible.append((locator, sample))

    if opts.max_prompt_tokens:
        kept = []
        for locator, sample in eligible:
            longest = max(
                len(tok.encode_batch([render_prompt(sample, cfg)[0]], opts.completions_add_special_tokens)[0])
                for cfg in configs
            )
            if longest > opts.max_prompt_tokens:
                _reject(result, locator, f"prompt_tokens_gt_{opts.max_prompt_tokens}", "", False)
            else:
                kept.append((locator, sample))
        eligible = kept
    result.eligible = len(eligible)

    rng = random.Random(f"{opts.seed}|{source.root_label}|{source.category}")
    if len(eligible) > opts.max_per_file:
        picked = rng.sample(range(len(eligible)), opts.max_per_file)
        eligible = [eligible[i] for i in sorted(picked)]

    for locator, sample in eligible:
        sample_id = f"{source.root_label}/{source.category}#{locator}"
        per_mode = {}
        for cfg in configs:
            prompt, continuation = render_prompt(sample, cfg)
            per_mode[cfg.label] = (prompt, continuation)
        prompts = [per_mode[c.label][0] for c in configs]
        prompt_ids = tok.encode_batch(prompts, opts.completions_add_special_tokens)
        continuation_ids = tok.encode_batch(
            [per_mode[c.label][1] for c in configs], False
        )
        modes = {}
        for cfg, p_ids, c_ids in zip(configs, prompt_ids, continuation_ids):
            modes[cfg.label] = {
                "prompt": per_mode[cfg.label][0],
                "thinking_mode": cfg.thinking_mode,
                "prompt_tokens": len(p_ids),
                "leading_bos_tokens": _leading(p_ids, opts.bos_token_id),
                "history_reasoning_rendered": sum(
                    bool(m.get("reasoning")) and m["reasoning"] in per_mode[cfg.label][0]
                    for m in sample.history
                ),
                "continuation_tokens": len(c_ids),
            }
        result.samples.append(
            {
                "id": sample_id,
                "category": source.category,
                "root": source.root_label,
                "source_file": str(source.path),
                "locator": locator,
                "info": sample.info,
                "modes": modes,
            }
        )


def _leading(ids: Sequence[int], token_id: Optional[int]) -> int:
    n = 0
    while n < len(ids) and ids[n] == token_id:
        n += 1
    return n


# ============================================================
# Input discovery
# ============================================================


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def discover(opts: argparse.Namespace, stats: Counter, skipped: List[Dict[str, str]]) -> List[SourceFile]:
    roots: List[Tuple[str, Path, bool]] = []
    for raw in opts.domain_roots:
        roots.append((raw, Path(raw).resolve(), False))
    if opts.general_root:
        roots.append((opts.general_root, Path(opts.general_root).resolve(), True))

    labels: Counter = Counter()
    files: List[SourceFile] = []
    extensions = {e if e.startswith(".") else "." + e for e in opts.extensions}
    for raw, root, is_general in roots:
        if not root.is_dir():
            raise SystemExit(f"input root not found: {raw}")
        label = root.name
        labels[label] += 1
        if labels[label] > 1:
            label = f"{label}~{labels[label]}"

        allowed_top = None
        if is_general:
            tops = sorted(p.name for p in root.iterdir())
            allowed_top = {opts.telecom_general_dirname}
            if opts.include_historical_general:
                allowed_top.add(opts.historical_general_dirname)
            for name in tops:
                verdict = "keep" if name in allowed_top else "skip"
                LOG.info("general root entry %-30s %s", name, verdict)
            for name in allowed_top:
                if not (root / name).is_dir():
                    raise SystemExit(f"expected directory missing under general root: {root / name}")

        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            rel_parts = current.relative_to(root).parts
            keep_dirs = []
            for d in sorted(dirnames):
                parts = rel_parts + (d,)
                if is_general and d in opts.exclude_dirnames:
                    skipped.append({"path": str(current / d), "reason": "excluded_dir"})
                    continue
                if is_general and len(parts) == 1 and d not in allowed_top:
                    skipped.append({"path": str(current / d), "reason": "general_subset_not_selected"})
                    continue
                keep_dirs.append(d)
            dirnames[:] = keep_dirs
            for name in sorted(filenames):
                path = current / name
                if is_general and not rel_parts:
                    skipped.append({"path": str(path), "reason": "file_at_general_root"})
                    continue
                if path.suffix.lower() not in extensions:
                    stats[f"skipped_extension:{path.suffix.lower() or '<none>'}"] += 1
                    continue
                files.append(SourceFile(root_label=label, root=root, path=path))
    return files


# ============================================================
# Report
# ============================================================


def distribution(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def pct(p: float) -> float:
        k = (len(ordered) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)

    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 2),
        "min": ordered[0],
        "p25": round(pct(0.25), 1),
        "p50": round(pct(0.5), 1),
        "p75": round(pct(0.75), 1),
        "p90": round(pct(0.9), 1),
        "p95": round(pct(0.95), 1),
        "p99": round(pct(0.99), 1),
        "max": ordered[-1],
    }


def build_report(opts, results, configs, samples, meta) -> Dict[str, Any]:
    reasons: Counter = Counter()
    conversions: Counter = Counter()
    for r in results:
        reasons.update(r.reasons)
        conversions.update(r.conversions)
    infos = [s["info"] for s in samples]
    user_turns = [i["history_user_turns"] for i in infos]
    buckets = Counter(
        "1" if n == 1 else "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else ">10"
        for n in user_turns
    )
    per_mode = {}
    for cfg in configs:
        rows = [s["modes"][cfg.label] for s in samples]
        per_mode[cfg.label] = {
            "thinking_mode": cfg.thinking_mode,
            "drop_thinking": cfg.drop_thinking,
            "encoder_reasoning_effort": cfg.vllm_effort,
            "effort_prefix_chars": len(cfg.effort_prefix),
            "samples": len(rows),
            "prompt_tokens": distribution([r["prompt_tokens"] for r in rows]),
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in rows),
            "samples_with_history_reasoning_rendered": sum(
                r["history_reasoning_rendered"] > 0 for r in rows
            ),
        }
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": meta,
        "totals": {
            "files_scanned": len(results),
            "files_failed": sum(r.fatal is not None for r in results),
            "files_contributing": sum(bool(r.samples) for r in results),
            "files_without_eligible_record": sum(r.eligible == 0 for r in results),
            "records_read": sum(r.records for r in results),
            "records_structurally_valid": sum(r.candidates for r in results),
            "records_eligible": sum(r.eligible for r in results),
            "samples": len(samples),
        },
        "modes": per_mode,
        "history": {
            "user_turns": distribution(user_turns),
            "user_turn_buckets": dict(sorted(buckets.items())),
            "messages": distribution([i["history_messages"] for i in infos]),
            "messages_without_system": distribution([i["history_messages_no_system"] for i in infos]),
            "assistant_turns": distribution([i["history_assistant_turns"] for i in infos]),
        },
        "tools": {
            "samples_with_history_tool_calls": sum(i["history_tool_calls"] > 0 for i in infos),
            "samples_with_tool_messages": sum(i["history_tool_messages"] > 0 for i in infos),
            "samples_with_tool_calls_or_results": sum(
                i["history_tool_calls"] > 0 or i["history_tool_messages"] > 0 for i in infos
            ),
            "samples_with_tools_definition": sum(i["has_tools_definition"] for i in infos),
            "samples_target_has_tool_calls": sum(i["target_has_tool_calls"] for i in infos),
            "samples_with_orphan_tool_messages": sum(i["orphan_tool_messages"] > 0 for i in infos),
            "samples_with_unmatched_tool_call_ids": sum(i["unmatched_tool_call_ids"] > 0 for i in infos),
        },
        "target": {
            "tokens": distribution([i["target_tokens"] for i in infos]),
            "samples_with_reasoning": sum(i["target_has_reasoning"] for i in infos),
            "counting": (
                "tokens(reasoning)+tokens(content)+tokens(DSML tool-call block), "
                "no special tokens, excludes </think> and EOS"
            ),
        },
        "other": {
            "samples_with_history_reasoning": sum(i["history_reasoning_turns"] > 0 for i in infos),
            "samples_with_qwen_think_switch": sum(i["qwen_think_switch_messages"] > 0 for i in infos),
            "samples_with_trailing_messages_dropped": sum(i["trailing_messages_dropped"] > 0 for i in infos),
        },
        "filter_reasons": dict(reasons.most_common()),
        "conversions_all_records": dict(conversions.most_common()),
        "per_file": [
            {
                "root": r.source.root_label,
                "category": r.source.category,
                "records": r.records,
                "valid": r.candidates,
                "eligible": r.eligible,
                "sampled": len(r.samples),
                "fatal": r.fatal,
            }
            for r in results
        ],
    }


def report_markdown(report: Dict[str, Any]) -> str:
    t = report["totals"]
    lines = [
        "# DeepSeek-V4 completion test set",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        "## 总览",
        "",
        "| 项 | 值 |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in t.items()]
    lines += ["", "## 各模式 prompt tokens（/v1/completions 实际分词口径）", ""]
    lines += ["| 模式 | thinking_mode | 样本 | mean | min | p50 | p90 | p99 | max |", "|---|---|---|---|---|---|---|---|---|"]
    for label, m in report["modes"].items():
        d = m["prompt_tokens"]
        lines.append(
            f"| {label} | {m['thinking_mode']} | {m['samples']} | {d.get('mean')} | {d.get('min')} | "
            f"{d.get('p50')} | {d.get('p90')} | {d.get('p99')} | {d.get('max')} |"
        )
    h = report["history"]
    lines += [
        "",
        "## 历史（原始消息口径，不含目标 assistant）",
        "",
        f"- 平均 user 轮数：{h['user_turns'].get('mean')}，分布：{h['user_turn_buckets']}",
        f"- 平均历史消息数（含 system）：{h['messages'].get('mean')}；不含 system：{h['messages_without_system'].get('mean')}",
        "",
        "## 工具",
        "",
    ]
    lines += [f"- {k}: {v}" for k, v in report["tools"].items()]
    lines += ["", "## 目标长度", "", f"- 口径：{report['target']['counting']}", f"- 分布：{report['target']['tokens']}"]
    lines += ["", "## 其他", ""] + [f"- {k}: {v}" for k, v in report["other"].items()]
    lines += ["", "## 过滤与异常原因（记录数）", ""]
    lines += [f"- {k}: {v}" for k, v in report["filter_reasons"].items()] or ["- 无"]
    lines += ["", "## 格式转换（全部读入记录）", ""]
    lines += [f"- {k}: {v}" for k, v in report["conversions_all_records"].items()] or ["- 无"]
    lines += ["", "## 各文件贡献", "", "| root | category | 记录 | 合法 | 合格 | 抽取 |", "|---|---|---|---|---|---|"]
    for f in report["per_file"]:
        lines.append(
            f"| {f['root']} | {f['category']} | {f['records']} | {f['valid']} | {f['eligible']} | {f['sampled']} |"
            + (f" 失败: {f['fatal']}" if f["fatal"] else "")
        )
    return "\n".join(lines) + "\n"


# ============================================================
# Main
# ============================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build a DeepSeek-V4 /v1/completions test set from SFT conversations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--domain-roots", nargs="+", default=list(DEFAULT_DOMAIN_ROOTS),
                   help="Roots read in full.")
    p.add_argument("--general-root", default=DEFAULT_GENERAL_ROOT,
                   help="Root read by subset rules below; empty string disables it.")
    p.add_argument("--exclude-dirnames", nargs="+", default=["开源数据"],
                   help="Directory names excluded anywhere under --general-root.")
    p.add_argument("--telecom-general-dirname", default="电信通用数据")
    p.add_argument("--historical-general-dirname", default="历史通用数据")
    p.add_argument("--include-historical-general", action="store_true",
                   help="Also read --historical-general-dirname under --general-root.")
    p.add_argument("--extensions", nargs="+", default=[".jsonl", ".json"])
    p.add_argument("--tokenizer-path", default="/sharenfs/DeepSeek-V4-Flash-0731-w8a8/")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--output-name", default="dsv4_completion_testset")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-per-file", type=int, default=8)
    p.add_argument("--min-target-tokens", type=int, default=100,
                   help="Keep a record only when target tokens are strictly greater.")
    p.add_argument("--max-prompt-tokens", type=int, default=0,
                   help="Optional upper bound on prompt tokens (0 = none).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--tokenize-batch-size", type=int, default=512)
    p.add_argument("--mode", choices=MODE_CHOICES, default="both")
    p.add_argument("--reasoning-effort", choices=EFFORT_CHOICES, default=None,
                   help="Request reasoning_effort; unset renders no effort prefix.")
    p.add_argument("--effort-semantics", choices=("vllm-0.27", "official-0731"), default="vllm-0.27")
    p.add_argument("--server-default-chat-template-kwargs", default="{}",
                   help="Same JSON as `vllm serve --default-chat-template-kwargs`.")
    p.add_argument("--keep-history-thinking", action="store_true", default=None,
                   help="Request drop_thinking=false (keep reasoning of earlier turns).")
    p.add_argument("--tools-placement", choices=("vllm", "official"), default="vllm")
    p.add_argument("--system-tools-text", choices=("extract", "keep"), default="extract",
                   help="Convert a Qwen '# Tools <tools>' system section into request tools.")
    p.add_argument("--qwen-think-switch", choices=("keep", "strip"), default="keep")
    p.add_argument("--completions-add-special-tokens", type=_bool, default=True,
                   help="add_special_tokens of the /v1/completions request (vLLM default true).")
    p.add_argument("--bos", choices=("auto", "keep", "strip"), default="auto",
                   help="auto: drop the rendered BOS text only if the tokenizer adds one itself.")
    p.add_argument("--log-level", default="INFO")
    return p


def _bool(value: str) -> bool:
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(value)


def main(argv: Optional[Sequence[str]] = None, tokenizer: Optional[Tokenizer] = None) -> Dict[str, Any]:
    opts = build_parser().parse_args(argv)
    if opts.max_per_file < 1 or opts.workers < 1:
        raise SystemExit("--max-per-file and --workers must be positive")
    out_dir = opts.output_dir.resolve()
    for root in [*opts.domain_roots, opts.general_root]:
        if root and _is_within(out_dir, Path(root).resolve()):
            raise SystemExit(f"--output-dir must not be inside an input root: {root}")
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = out_dir / opts.output_name
    log_path = Path(f"{prefix}_run.log")
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    logging.basicConfig(level=opts.log_level, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)

    tok = tokenizer or Tokenizer(opts.tokenizer_path, opts.trust_remote_code)
    specials = {
        "bos": enc.bos_token, "eos": enc.eos_token, "user": enc.USER_SP_TOKEN,
        "assistant": enc.ASSISTANT_SP_TOKEN, "think": enc.thinking_start_token,
        "/think": enc.thinking_end_token,
    }
    special_ids = {k: tok.token_id(v) for k, v in specials.items()}
    for key in ("bos", "eos", "user", "assistant"):
        if special_ids[key] is None:
            raise SystemExit(f"tokenizer does not encode {specials[key]!r} as one token")
    opts.bos_token_id = special_ids["bos"]
    tok.self_check([
        enc.bos_token + "你好" + enc.USER_SP_TOKEN + "hello world" + enc.ASSISTANT_SP_TOKEN + "</think>",
        "  leading spaces\n\n<｜DSML｜tool_calls> 数据",
        "plain",
    ])
    probe_on = tok.encode_batch(["probe"], True)[0]
    probe_off = tok.encode_batch(["probe"], False)[0]
    tokenizer_adds_bos = probe_on[:1] == [opts.bos_token_id] and probe_off[:1] != [opts.bos_token_id]
    if opts.bos == "auto":
        strip_bos = opts.completions_add_special_tokens and tokenizer_adds_bos
    else:
        strip_bos = opts.bos == "strip"
    configs = build_render_configs(opts, strip_bos)

    outputs = {cfg.label: Path(f"{prefix}_{cfg.label}.jsonl") for cfg in configs}
    side = {
        "meta": Path(f"{prefix}_samples_meta.jsonl"),
        "report": Path(f"{prefix}_report.json"),
        "report_md": Path(f"{prefix}_report.md"),
        "errors": Path(f"{prefix}_errors.jsonl"),
        "log": log_path,
    }
    existing = [p for p in [*outputs.values(), *side.values()] if p.exists()]
    if existing and not opts.overwrite:
        raise SystemExit("output exists (use --overwrite): " + ", ".join(map(str, existing)))
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)

    LOG.info("tokenizer %s; special ids %s; tokenizer adds BOS: %s; strip rendered BOS: %s",
             tok.name, special_ids, tokenizer_adds_bos, strip_bos)
    for cfg in configs:
        LOG.info("mode %s", cfg)

    discover_stats: Counter = Counter()
    skipped: List[Dict[str, str]] = []
    files = discover(opts, discover_stats, skipped)
    for item in skipped:
        LOG.info("skip %s (%s)", item["path"], item["reason"])
    LOG.info("%d input files; %s", len(files), dict(discover_stats))

    results: List[FileResult] = []
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(files), desc="files", unit="file", dynamic_ncols=True)
    except ImportError:
        bar = None
    kept = 0
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        futures = [pool.submit(process_file, f, opts, tok, configs) for f in files]
        for future in as_completed(futures):
            r = future.result()
            results.append(r)
            kept += len(r.samples)
            if r.fatal:
                LOG.error("file failed: %s: %s", r.source.path, r.fatal)
            if bar is not None:
                bar.update(1)
                bar.set_postfix(samples=kept)
    if bar is not None:
        bar.close()

    order = {(f.root_label, f.category): i for i, f in enumerate(files)}
    results.sort(key=lambda r: order[(r.source.root_label, r.source.category)])
    samples = [s for r in results for s in r.samples]
    ids = [s["id"] for s in samples]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate sample ids")
    for s in samples:
        for label, m in s["modes"].items():
            if m["leading_bos_tokens"] != 1:
                raise SystemExit(f"{s['id']} [{label}]: {m['leading_bos_tokens']} leading BOS tokens")
    if len(configs) > 1:
        for s in samples:
            texts = [s["modes"][c.label]["prompt"] for c in configs]
            if len(set(texts)) != len(texts):
                raise SystemExit(f"{s['id']}: two modes rendered the same prompt")

    meta = {
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "tokenizer": tok.name,
        "special_token_ids": special_ids,
        "tokenizer_adds_bos": tokenizer_adds_bos,
        "strip_rendered_bos": strip_bos,
        "completions_add_special_tokens": opts.completions_add_special_tokens,
        "encoder": "specforge/data/encoding_dsv4.py (= vLLM 0.27 vllm/tokenizers/deepseek_v4_encoding.py)",
        "skipped_paths": skipped,
        "discover": dict(discover_stats),
        "modes": [cfg.__dict__ | {"effort_prefix": cfg.effort_prefix[:40]} for cfg in configs],
        **{k: getattr(opts, k) for k in (
            "domain_roots", "general_root", "include_historical_general", "exclude_dirnames",
            "max_per_file", "min_target_tokens", "max_prompt_tokens", "seed", "workers", "mode",
            "reasoning_effort", "effort_semantics", "server_default_chat_template_kwargs",
            "tools_placement", "system_tools_text", "qwen_think_switch", "bos",
        )},
    }
    report = build_report(opts, results, configs, samples, meta)

    def write_atomic(path: Path, text: str) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def jsonl(rows) -> str:
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    for cfg in configs:
        write_atomic(outputs[cfg.label], jsonl(
            {"id": s["id"], "category": s["category"], "turns": [s["modes"][cfg.label]["prompt"]]}
            for s in samples
        ))
    write_atomic(side["meta"], jsonl(
        {
            "id": s["id"], "category": s["category"], "root": s["root"],
            "source_file": s["source_file"], "locator": s["locator"], **s["info"],
            "modes": {k: {kk: vv for kk, vv in v.items() if kk != "prompt"} for k, v in s["modes"].items()},
        }
        for s in samples
    ))
    write_atomic(side["errors"], jsonl(e for r in results for e in r.errors))
    write_atomic(side["report"], json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_atomic(side["report_md"], report_markdown(report))

    LOG.info("samples: %d from %d files", len(samples), report["totals"]["files_contributing"])
    for label, path in outputs.items():
        LOG.info("wrote %s", path)
    LOG.info("report %s", side["report_md"])
    logging.getLogger().removeHandler(file_handler)
    file_handler.close()
    return report


if __name__ == "__main__":
    main()
