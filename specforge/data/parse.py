import json
import re
import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import torch
from transformers import PreTrainedTokenizer

from . import encoding_dsv4
from .encoders.deepseek_v4 import encode_messages as encode_deepseek_v4_messages
from .template import ChatTemplate

__all__ = [
    "DeepSeekV4OfficialParser",
    "DeepSeekV4Parser",
    "GeneralParser",
    "GLMParser",
    "HarmonyParser",
    "Qwen38TraceParser",
    "ThinkingParser",
]


class Parser(ABC):

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.standard_keys = {"role", "content", "tool_calls"}

    @abstractmethod
    def parse(
        self, conversation: "Conversation", max_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parse the conversation into a list of tensors.

        Args:
            conversation: The conversation to parse.

        Returns:
            A list of tensors: [input_ids, loss_mask]
        """

    def _sanitize_message(self, message: dict) -> dict:
        """
        Clean up individual messages, handling the following issues:
        1. `tool_calls` is a string → Parse as a list
        2. `tool_calls[].function.arguments` is a string → Parse as a dictionary
        3. Non-standard fields (extra, etc.) in `tool_calls[]` → Remove
        """
        cleaned = {k: v for k, v in message.items() if k in self.standard_keys}

        # ===== handle tool_calls =====
        if "tool_calls" in cleaned:
            tool_calls = cleaned["tool_calls"]

            # tool_calls is a string → Parsing
            if isinstance(tool_calls, str):
                try:
                    tool_calls = json.loads(tool_calls)
                except json.JSONDecodeError:
                    warnings.warn(
                        f"Failed to parse tool_calls JSON string, removing tool_calls"
                    )
                    cleaned.pop("tool_calls", None)
                    return cleaned

            # Clean each tool_call
            if isinstance(tool_calls, list):
                sanitized_tool_calls = []

                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue

                    # Only retain the standard fields: id, type, function
                    clean_tc = {
                        "id": tc.get("id", ""),
                        "type": tc.get("type", "function"),
                    }

                    # handle function
                    func = tc.get("function", {})
                    if isinstance(func, dict):
                        clean_func = {
                            "name": func.get("name", ""),
                        }

                        arguments = func.get("arguments", {})
                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                warnings.warn(
                                    f"Failed to parse arguments for tool '{clean_func['name']}': "
                                    f"{arguments[:100]}..."
                                )
                                arguments = {}

                        clean_func["arguments"] = arguments
                        clean_tc["function"] = clean_func

                    sanitized_tool_calls.append(clean_tc)

                cleaned["tool_calls"] = sanitized_tool_calls

        return cleaned

    def _normalize_message(self, message: dict) -> dict:
        role = message.get("role", message.get("from", ""))
        content = message.get("content") or message.get("value") or ""

        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"

        normalized = {**message, "role": role, "content": content}
        normalized.pop("from", None)
        normalized.pop("value", None)
        return normalized


_harmony_encoding = None


class GeneralParser(Parser):

    allow_chat_template_fallback = True

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.system_prompt = chat_template.system_prompt
        self.user_message_separator = f"{chat_template.end_of_turn_token}"
        self.assistant_message_separator = f"{chat_template.assistant_header}"
        self.set_assistant_pattern(chat_template)

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        conversation = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tool if tool else None,
            **kwargs,
        )
        return conversation

    @staticmethod
    def _prepare_system_message(message: dict) -> dict:
        return {"role": "system", "content": message["content"]}

    def set_assistant_pattern(
        self, chat_template: ChatTemplate, preserve_thinking: bool | None = None
    ):
        if chat_template.assistant_pattern_type == "longcat":
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + re.escape("[Round ")
                + r"\d+"
                + re.escape("] USER:")
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "inkling":
            terminators = "|".join(
                re.escape(token)
                for token in (
                    "<|message_user|>",
                    "<|message_tool|>",
                    "<|message_system|>",
                )
            )
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + terminators
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "deepseek-v4":
            # The prompt-side thinking delimiter belongs to the template, not
            # to the model's output, so it stays outside the captured span.
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"(?:<think>|</think>)?"
                + r"([\s\S]*?(?:"
                + re.escape(self.chat_template.end_of_turn_token)
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "glm":
            # Stop before any next role, leaving assistant headers for the next match.
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"(?:</think>)?"
                + r"([\s\S]*?)(?="
                + re.escape(self._end_of_turn_token())
                + r"|<\|(?:assistant|system|observation)\|>|$)"
            )
        else:
            assistant_header = re.escape(self.assistant_message_separator)
            if (
                preserve_thinking is not None
                and self.assistant_message_separator.endswith("<think>\n")
            ):
                # History rendered with preserve_thinking=False has no thinking opener.
                assistant_header = (
                    re.escape(self.assistant_message_separator[: -len("<think>\n")])
                    + r"(?:<think>\n)?"
                )
            self.assistant_pattern = (
                assistant_header
                + r"([\s\S]*?(?:"
                + re.escape(self._end_of_turn_token())
                + "|$))"
            )

    def _end_of_turn_token(self) -> str:
        end_of_turn_token = self.chat_template.end_of_turn_token
        if not end_of_turn_token:
            pattern_type = self.chat_template.assistant_pattern_type
            raise ValueError(
                f"assistant_pattern_type={pattern_type!r} needs the chat "
                "template's end_of_turn_token to end each supervised "
                "assistant turn"
            )
        return end_of_turn_token

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
        **kwargs,
    ) -> Dict[str, List[torch.Tensor]]:
        self.set_assistant_pattern(
            self.chat_template, preserve_thinking=kwargs.get("preserve_thinking")
        )
        if preformatted and kwargs.get("preserve_thinking") is False:
            conversation = self._drop_previous_chatml_thinking(conversation)
        if not preformatted:
            conversation = [
                self._normalize_message(message) for message in conversation
            ]
            messages = []

            if conversation[0]["role"] == "system":
                warnings.warn(
                    f"The first message is from system, we will use the system prompt from the data and ignore the system prompt from the template"
                )
                messages.append(self._prepare_system_message(conversation[0]))
                conversation = conversation[1:]
            else:
                if self.system_prompt:
                    messages.append({"role": "system", "content": self.system_prompt})

            while conversation and conversation[0]["role"] != "user":
                warnings.warn(
                    f"Dropping leading '{conversation[0]['role']}' message before the first user turn."
                )
                conversation = conversation[1:]

            assistant_predecessors = {"user", "tool"}
            if self.chat_template.allow_consecutive_assistant:
                assistant_predecessors.add("assistant")
            for j, sentence in enumerate(conversation):
                role = sentence["role"]
                if j == 0:
                    if role != "user":
                        warnings.warn(
                            f"Conversation must start with a 'user' role, but found '{role}'. Conversation truncated."
                        )
                        break
                else:
                    prev_role = conversation[j - 1]["role"]
                    if role == "tool" and prev_role not in ["assistant", "tool"]:
                        warnings.warn(
                            f"A 'tool' message must follow an 'assistant' or 'tool' message, but was preceded by '{prev_role}'. Conversation truncated."
                        )
                        break
                    if role == "assistant" and prev_role not in assistant_predecessors:
                        warnings.warn(
                            f"An 'assistant' message must follow a 'user' or 'tool' message, but was preceded by '{prev_role}'. Conversation truncated."
                        )
                        break
                sentence = self._sanitize_message(sentence)
                messages.append(sentence)
            try:
                conversation = self.apply_chat_template(messages, tool=tool, **kwargs)
            except IndexError:
                # HF chat templates index messages[0] and fail on an empty list,
                # which happens when the conversation has no 'user' turn and the
                # template has no default system prompt.
                if messages:
                    raise
                warnings.warn(
                    "Skipping conversation with no 'user' turn: nothing to render."
                )
                return None
            except (ValueError, TypeError):
                if not self.allow_chat_template_fallback:
                    raise
                # Fallback rendering for tokenizers without built-in chat_template
                warnings.warn(
                    "Tokenizer does not have a chat_template, using fallback rendering."
                )
                parts = []
                bos_token = getattr(self.tokenizer, "bos_token", None)
                user_header = self.chat_template.user_header or ""
                assistant_header = self.chat_template.assistant_header or ""
                end_of_turn = self.chat_template.end_of_turn_token or ""

                # Add BOS token at the start
                if bos_token:
                    parts.append(bos_token)

                for msg in messages:
                    if msg["role"] == "system":
                        parts.append(msg["content"])
                    elif msg["role"] == "user":
                        parts.append(f"{user_header}{msg['content']}")
                    elif msg["role"] == "assistant":
                        parts.append(f"{assistant_header}{msg['content']}{end_of_turn}")
                conversation = "".join(parts)

        return self._encode_with_loss_mask(
            conversation, max_length, train_only_last_turn
        )

    @staticmethod
    def _drop_previous_chatml_thinking(conversation: str) -> str:
        """Apply Qwen's preserve_thinking=False rule to already rendered ChatML."""
        turn_pattern = re.compile(
            r"<\|im_start\|>(user|assistant|system|tool)\n([\s\S]*?)<\|im_end\|>"
        )
        turns = list(turn_pattern.finditer(conversation))
        if not turns:
            raise ValueError(
                "preserve_thinking=False on preformatted input requires ChatML turns"
            )
        last_query = -1
        for turn in reversed(turns):
            content = turn[2].strip()
            if turn[1] == "user" and not (
                content.startswith("<tool_response>")
                and content.endswith("</tool_response>")
            ):
                last_query = turn.start()
                break
        parts = []
        cursor = 0
        for turn in turns:
            if turn[1] == "assistant" and turn.start() < last_query:
                content = re.sub(
                    r"\A<think>\n[\s\S]*?\n</think>\n\n", "", turn[2], count=1
                )
                parts.extend((conversation[cursor : turn.start(2)], content))
                cursor = turn.end(2)
        parts.append(conversation[cursor:])
        return "".join(parts)

    def _encode_with_loss_mask(
        self,
        conversation: str,
        max_length: int,
        train_only_last_turn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize rendered text and supervise the assistant spans in it."""
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id

        # get input_ids
        encoding = self.tokenizer(
            conversation,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoding.input_ids[0]
        loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

        matches = list(re.finditer(self.assistant_pattern, conversation, re.DOTALL))
        if train_only_last_turn and matches:
            matches = [matches[-1]]  # Only keep the last match

        for match in matches:
            content_start_char = match.start(1)
            content_end_char = match.end(1)

            # --- Core Alternative Operation: Calculate Token Index Based on Prefix String Length ---
            # Encode the text "assistant start", the length of which is the position of the starting token.
            prefix_ids = self.tokenizer.encode(
                conversation[:content_start_char],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            # Encodes the text "assistant end", the length of which is the position of the end token.
            full_ids = self.tokenizer.encode(
                conversation[:content_end_char],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )

            start_token_idx = len(prefix_ids)
            end_token_idx = len(full_ids)

            # Handling out-of-bounds errors caused by truncation
            actual_start = min(start_token_idx, len(input_ids))
            actual_end = min(end_token_idx, len(input_ids))

            if actual_start < actual_end:
                loss_mask[actual_start:actual_end] = 1

        # Zero out loss_mask for ignore_tokens
        ignore_tokens = self.chat_template.ignore_token
        if ignore_tokens:
            for token_str in ignore_tokens:
                start = 0
                while True:
                    idx = conversation.find(token_str, start)
                    if idx == -1:
                        break
                    ignore_start_char = idx
                    ignore_end_char = idx + len(token_str)

                    prefix_ids = self.tokenizer.encode(
                        conversation[:ignore_start_char],
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_length,
                    )
                    full_ids = self.tokenizer.encode(
                        conversation[:ignore_end_char],
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_length,
                    )

                    start_token_idx = min(len(prefix_ids), len(input_ids))
                    end_token_idx = min(len(full_ids), len(input_ids))

                    if start_token_idx < end_token_idx:
                        loss_mask[start_token_idx:end_token_idx] = 0

                    start = ignore_end_char

        return input_ids, loss_mask


class HarmonyParser(Parser):
    def __init__(self, tokenizer: PreTrainedTokenizer, chat_template: ChatTemplate):
        super().__init__(tokenizer, chat_template)
        self.reasoning_levels = ["low", "medium", "high"]
        self.default_reasoning_level = "low"

    def build_single_turn_prompt(
        self,
        prompt_text: str,
        role: str,
        content: str,
    ) -> str:
        """Embed user message into the required prompt template."""
        if role == "system":
            prompt_text = f"<|start|>system<|message|>{content}<|end|>"
        elif role == "assistant_reasoning_effort":
            prompt_text = f"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2025-06-28\n\nReasoning: {content.lower()}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        elif role == "user":
            prompt_text += f"<|start|>user<|message|>{content}<|end|>"
        elif role == "assistant_analysis":
            prompt_text += (
                f"<|start|>assistant<|channel|>analysis<|message|>{content}<|end|>"
            )
        elif role == "assistant_commentary":
            prompt_text += (
                f"<|start|>assistant<|channel|>commentary<|message|>{content}<|end|>"
            )
        elif role == "assistant_final":
            prompt_text += (
                f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>"
            )
        else:
            raise ValueError(f"Unknown role: {role}")
        return prompt_text

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
    ) -> List[torch.Tensor]:
        if not preformatted:
            prompt_text = ""
            for j, message in enumerate(conversation):
                if j == 0 and (
                    message["role"] != "system"
                    and message["role"] != "assistant_reasoning_effort"
                ):
                    prompt_text = self.build_single_turn_prompt(
                        prompt_text,
                        "assistant_reasoning_effort",
                        self.default_reasoning_level,
                    )
                prompt_text = self.build_single_turn_prompt(
                    prompt_text, message["role"], message["content"]
                )
            conversation = prompt_text

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id

        encoding = self.tokenizer(
            conversation,
            return_offsets_mapping=True,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoding.input_ids[0]
        offsets = encoding.offset_mapping[0]
        loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

        # Find spans of assistant responses using regex
        # We match `<|start|>assistant` and only extract the content following it.
        # This continues until `<|start|>user<|message|>` appears, or until the end of the string.
        pattern = re.compile(
            r"<\|start\|>assistant([\s\S]*?)(?=<\|start\|>user<\|message\|>|$)"
        )

        # Find all matching segments
        matches = list(pattern.finditer(conversation))
        if train_only_last_turn and matches:
            matches = [matches[-1]]  # Only keep the last match

        for match in matches:
            # match.start(0) is the start index of the full match (including `<|start|>assistant`)
            # match.start(1) is the start index of the first capture group (excluding `<|start|>assistant`)
            # match.end(1) is the end index of the content
            start_char = match.start(1)
            end_char = match.end(1)

            # Map character indices to token indices
            for idx, (ts, te) in enumerate(offsets):
                # Set mask to 1 only if the token's character range falls entirely within the "content area"
                if ts >= start_char and te <= end_char:
                    loss_mask[idx] = 1

        return input_ids, loss_mask


class ThinkingParser(GeneralParser):
    """
    Parser for thinking/reasoning models.

    This parser processes the entire conversation (not just the last turn).
    It handles reasoning_content and tool_calls in assistant messages.
    The loss mask covers from assistant_header to end_of_turn_token (inclusive).
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys = {
            "role",
            "content",
            "tool_calls",
            "reasoning_content",
            "name",
            "tool_call_id",
        }

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        """Apply chat template to all messages, handling reasoning_content and tool_calls."""
        # See GeneralParser.apply_chat_template: pass `None` rather than an empty
        # list so templates don't enter tool-use mode when there are no tools.
        conversation = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            add_special_tokens=False,
            tools=tool if tool else None,
            **kwargs,
        )
        return conversation

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
        **kwargs,
    ) -> Dict[str, List[torch.Tensor]]:
        """Parse conversation, processing all assistant turns for loss mask."""
        if self.chat_template.enable_thinking is not None:
            kwargs["enable_thinking"] = self.chat_template.enable_thinking
        return super().parse(
            conversation, max_length, preformatted, train_only_last_turn, tool, **kwargs
        )


class Qwen38TraceParser(ThinkingParser):
    """Render verbatim trace system prompts that may already contain Qwen's preamble."""

    xhigh_preamble = (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    )

    def apply_chat_template(self, messages, tool, **kwargs):
        if messages and messages[0]["role"] == "system":
            content = messages[0]["content"]
            # The tokenizer reinserts this line at the front for xhigh. Only
            # adjust the render-time copy, retaining every custom instruction.
            first, _, rest = content.partition("\n")
            if (
                first.rstrip("\r") == self.xhigh_preamble
                and kwargs.get("enable_thinking", True)
                and kwargs.get("reasoning_effort", "xhigh") == "xhigh"
            ):
                messages = [{**messages[0], "content": rest}, *messages[1:]]

            # The source may contain the same schemas both inline and in tools.
            # Keep the original section and render only additional definitions.
            if tool and "<tools>" in content:
                block = re.search(r"(?ms)^<tools>\s*(?=[{\[])(.*?)</tools>", content)
                if block:
                    body = block[1].strip()
                    embedded = []
                    decoder = json.JSONDecoder()
                    try:
                        while body:
                            obj, end = decoder.raw_decode(body)
                            for entry in obj if isinstance(obj, list) else [obj]:
                                if (
                                    isinstance(entry, dict)
                                    and "function" not in entry
                                    and "name" in entry
                                ):
                                    entry = {"type": "function", "function": entry}
                                embedded.append(entry)
                            body = body[end:].lstrip()
                    except ValueError:
                        embedded = []
                    tool = [t for t in tool if t not in embedded]
        return super().apply_chat_template(messages, tool, **kwargs)


class DeepSeekV4OfficialParser(ThinkingParser):
    """Render DeepSeek-V4 conversations with its official Python encoder."""

    allow_chat_template_fallback = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys.update(
            {
                "content_blocks",
                "mask",
                "response_format",
                "task",
                "tools",
                "wo_eos",
            }
        )

    def _sanitize_message(self, message: dict) -> dict:
        cleaned = {k: v for k, v in message.items() if k in self.standard_keys}
        tool_calls = cleaned.get("tool_calls")
        if isinstance(tool_calls, str):
            try:
                tool_calls = json.loads(tool_calls)
            except json.JSONDecodeError:
                warnings.warn(
                    "Failed to parse tool_calls JSON string, removing tool_calls"
                )
                cleaned.pop("tool_calls", None)
                return cleaned

        if isinstance(tool_calls, list):
            sanitized_tool_calls = []
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue
                arguments = function.get("arguments", "{}")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                sanitized_tool_calls.append(
                    {
                        "id": tool_call.get("id", ""),
                        "type": tool_call.get("type", "function"),
                        "function": {
                            "name": function.get("name", ""),
                            "arguments": arguments,
                        },
                    }
                )
            cleaned["tool_calls"] = sanitized_tool_calls

        return cleaned

    def _prepare_system_message(self, message: dict) -> dict:
        return self._sanitize_message(message)

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        messages = [dict(message) for message in messages]
        if tool:
            for message in messages:
                if message["role"] in ("system", "developer"):
                    message.setdefault("tools", tool)
                    break
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": tool})

        enable_thinking = kwargs.pop("enable_thinking", False)
        return encode_deepseek_v4_messages(
            messages,
            thinking_mode="thinking" if enable_thinking else "chat",
            context=kwargs.pop("context", None),
            drop_thinking=kwargs.pop("drop_thinking", True),
            add_default_bos_token=kwargs.pop("add_default_bos_token", True),
            reasoning_effort=kwargs.pop("reasoning_effort", None),
        )


class GLMParser(ThinkingParser):
    """Render GLM templates while preserving reasoning and tool-result identity."""

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        kwargs.setdefault("enable_thinking", False)
        return super().apply_chat_template(messages, tool, **kwargs)


class DeepSeekV4Parser(GeneralParser):
    """Render DeepSeek-V4 conversations exactly as vLLM renders a chat request.

    DeepSeek-V4 checkpoints ship no Jinja chat template. With
    ``--tokenizer-mode deepseek_v4``, vLLM (and vLLM-Ascend on top of it)
    renders every request with its own encoder: ``vllm/tokenizers/deepseek_v4.py``
    calling ``deepseek_v4_encoding.encode_messages``, vendored here as
    ``encoding_dsv4``. This parser applies the same request handling before
    calling it, so a trajectory tokenizes like the prompt the target serves:
    ``reasoning_content`` is renamed to ``reasoning``, tools declared on the
    system message travel as request tools and open their own leading system
    message, and ``drop_thinking`` / ``reasoning_effort`` keep vLLM's defaults.

    A conversation is rendered in thinking mode when any assistant turn carries
    reasoning, as a request sent with thinking enabled would be, and in chat
    mode otherwise. The encoder then decides which reasoning survives: every
    turn's when tools are declared, otherwise only the turns after the last
    user message.
    """

    _roles = ("system", "user", "assistant", "tool")

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys = {
            "role",
            "content",
            "reasoning",
            "reasoning_content",
            "tool_calls",
            "tool_call_id",
            "tools",
        }

    def render(self, conversation: "Conversation", tool: List[Dict] = ()) -> str:
        messages = []
        request_tools = None
        seen_user = False
        for raw_message in conversation:
            message = self._sanitize_message(self._normalize_message(raw_message))
            # Arrow fills keys a message lacks with None; the encoder expects
            # them absent.
            message = {k: v for k, v in message.items() if v is not None}
            role = message["role"]
            if role not in self._roles:
                warnings.warn(
                    f"Unsupported DeepSeek-V4 role {role!r}. Conversation truncated."
                )
                break
            if role == "system":
                if messages:
                    warnings.warn(
                        "A 'system' message is only supported as the first "
                        "message. Conversation truncated."
                    )
                    break
            elif role == "user":
                seen_user = True
            elif not seen_user:
                warnings.warn(
                    f"Dropping leading '{role}' message before the first user turn."
                )
                continue
            else:
                allowed = ("user", "tool") if role == "assistant" else ("assistant", "tool")
                previous = messages[-1]["role"]
                if previous not in allowed:
                    warnings.warn(
                        f"A '{role}' message must follow {' or '.join(allowed)}, "
                        f"but was preceded by '{previous}'. Conversation truncated."
                    )
                    break
            # vLLM keeps tools only on developer messages; a trajectory's tools
            # reach it as the request's `tools` argument instead.
            message_tools = message.pop("tools", None)
            if isinstance(message_tools, str):
                message_tools = json.loads(message_tools)
            if role == "system" and message_tools:
                request_tools = message_tools
            # vLLM renames the deprecated reasoning_content to reasoning.
            reasoning_content = message.pop("reasoning_content", None)
            if reasoning_content is not None and message.get("reasoning") is None:
                message["reasoning"] = reasoning_content
            if not message.get("reasoning"):
                message.pop("reasoning", None)
            messages.append(message)

        if tool:
            if request_tools:
                warnings.warn(
                    "Both the row and its system message declare tools; "
                    "keeping the system message's."
                )
            else:
                request_tools = list(tool)

        thinking_mode = (
            "thinking"
            if any(
                message["role"] == "assistant" and message.get("reasoning")
                for message in messages
            )
            else "chat"
        )
        # As vllm/tokenizers/deepseek_v4.py::apply_chat_template does: request
        # tools always open a new system message at the front, ahead of any
        # system prompt, and the encoder keeps drop_thinking=True and no
        # reasoning-effort prefix unless a request asks for one.
        if request_tools:
            messages.insert(0, {"role": "system", "tools": request_tools})
        return encoding_dsv4.encode_messages(
            messages,
            thinking_mode=thinking_mode,
            drop_thinking=True,
            reasoning_effort=None,
        )

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: List[Dict] = [],
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Leftover dataset columns arrive as kwargs; the encoder takes none.
        del kwargs
        if not preformatted:
            conversation = self.render(conversation, tool)
        return self._encode_with_loss_mask(
            conversation, max_length, train_only_last_turn
        )
