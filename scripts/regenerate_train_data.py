"""
This script will re-generate the dataset from target model,
which better aligns the draft model with the target model’s output distribution.

Usage:
1. Set up one or more SGLang servers for the target model.

python3 -m sglang.launch_server \
	--model Qwen/Qwen3.5-35B-A3B \
	--mem-fraction-static 0.7 \
	--tp 1 \
	--trust-remote-code \
    --cuda-graph-max-bs 128 \
	--host 0.0.0.0 \
	--port 30000 \
	--dtype bfloat16 \
    --reasoning-parser qwen3


2. Regenerate the dataset using the `regenerate_train_data.py` script.
python scripts/regenerate_train_data.py \
    --model Qwen/Qwen3.5-35B-A3B \
    --concurrency 128 \
    --max-tokens 4096 \
    --server-address localhost:30000 localhost:30010 localhost:30020 localhost:30030 localhost:30040 localhost:30050 localhost:30060 localhost:30070 \
    --temperature 0.8 \
    --input-file-path /data/jiapingW/pr/SpecForge/cache/dataset/opc_train_first_turn.jsonl \
    --output-file-path ./cache/dataset/opc_train_regen_first_turn.jsonl \
    --resume \
    --reasoning save

3. Agent trajectories: --regen-last-turn.
The default mode regenerates every assistant turn of a user/assistant chat. An
agent trajectory cannot be replayed that way: its tool responses answer the
tool calls the original model made, so a regenerated call would leave them
answering a question nobody asked. --regen-last-turn instead keeps the whole
prefix (system, user, assistant tool calls, tool responses) as it is, sends it
once together with the row's `tools`, and appends the single assistant turn the
target writes next -- a tool call or a final answer. The row's last message
must therefore be `user` or `tool`; a trailing assistant turn is treated as the
reference answer and dropped. The prefix is written back exactly as it was sent
(history reasoning removed), so training renders the prompt the target saw.
Supervise these files on the last turn only (prepare_hidden_states.py
--last-turn-data-path): the earlier assistant turns are not the target's.

Serve with a tool parser (vLLM: --enable-auto-tool-choice --tool-call-parser
qwen3_coder) to get structured `tool_calls` back, or pass --tool-choice none to
keep the call as raw text in `content`. --return-token-ids additionally stores
the token ids vLLM prefilled and sampled, which
scripts/check_chat_format_consistency.py --last-turn compares against the
training render.
"""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

from tqdm import tqdm

try:
    from openai import OpenAI
except ModuleNotFoundError as exc:
    OpenAI = None
    _OPENAI_IMPORT_ERROR = exc
else:
    _OPENAI_IMPORT_ERROR = None

try:
    from scripts.conversation_validation import has_think_marker, validate_conversation
except ModuleNotFoundError:
    from conversation_validation import has_think_marker, validate_conversation


# vLLM deprecated ``reasoning_content`` in favour of ``reasoning`` and renames the
# field on both the request and the response, so a server new enough to do that
# returns reasoning under a name this script used to miss entirely -- every row
# then failed the non-empty check below. Read whichever name the server used, and
# keep the old one first so an older server is unaffected.
REASONING_FIELDS = ("reasoning_content", "reasoning")


def extract_reasoning(response_message: Any) -> str | None:
    """Return the reasoning text a chat response carries, under either name."""
    for field in REASONING_FIELDS:
        value = getattr(response_message, field, None)
        if isinstance(value, str):
            return value
    model_extra = getattr(response_message, "model_extra", None)
    if isinstance(model_extra, dict):
        for field in REASONING_FIELDS:
            value = model_extra.get(field)
            if isinstance(value, str):
                return value
    return None


def validate_regen_input(data: Any) -> str | None:
    """Return why a ShareGPT row cannot be regenerated, or ``None``."""
    if not isinstance(data, dict):
        return "Expected a JSON object"

    return validate_conversation(
        data.get("conversations"),
        error_style="regeneration",
    )


LAST_TURN_ROLES = ("system", "user", "assistant", "tool")
# The prefix fields that reach the chat template. Reasoning is left out on
# purpose, as build_query_kwargs drops it from history in the default mode:
# whether a server forwards it to the template depends on its version, and the
# saved prefix has to be the prompt the target actually saw.
LAST_TURN_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def get_row_messages(data: Dict[str, Any]) -> Any:
    """Return a row's message list, under ShareGPT's key or OpenAI's."""
    if "conversations" in data:
        return data["conversations"]
    return data.get("messages")


def _as_plain(value: Any) -> Any:
    """Turn an OpenAI client object (or a test stub) into dicts and lists."""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return {key: _as_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_as_plain(item) for item in value]
    if hasattr(value, "__dict__"):
        return {key: _as_plain(item) for key, item in vars(value).items()}
    return value


def normalize_tool_calls(tool_calls: Any) -> List[Dict[str, Any]]:
    """Return OpenAI-shaped tool calls whose arguments are a JSON object string.

    vLLM and the training parser both ``json.loads`` the arguments before the
    template renders them, so a call stored this way renders the same on both
    sides. Raises ``ValueError`` for a call that cannot be sent.
    """
    if isinstance(tool_calls, str):
        tool_calls = json.loads(tool_calls)
    tool_calls = _as_plain(tool_calls)
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError("tool_calls must be a non-empty list")
    normalized = []
    for index, call in enumerate(tool_calls):
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise ValueError(f"tool call {index} has no function object")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tool call {index} has no function name")
        arguments = function.get("arguments")
        if arguments is None or arguments == "":
            arguments = {}
        elif isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError(f"tool call {index} arguments are not a JSON object")
        normalized.append(
            {
                "id": call.get("id") or f"call_{index}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return normalized


def build_last_turn_prompt(messages: Any) -> List[Dict[str, Any]]:
    """Return the prefix --regen-last-turn sends, or raise ``ValueError``.

    A trailing assistant turn is the reference answer and is dropped; what is
    left has to end where the target speaks next, on a user or tool message.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("Missing or empty conversations list")
    messages = list(messages)
    if isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
        messages.pop()

    prompt: List[Dict[str, Any]] = []
    saw_user = False
    calls_open = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"Invalid message at position {index}: expected object")
        role = message.get("role")
        if role not in LAST_TURN_ROLES:
            raise ValueError(f"Invalid message role: {role}")
        previous = prompt[-1]["role"] if prompt else None
        content = message.get("content")

        if role == "system":
            if prompt:
                raise ValueError("System message must be at the beginning")
        elif not saw_user and role != "user":
            if role == "assistant":
                raise ValueError("Data starts with an assistant message")
            raise ValueError(f"Data starts with a {role} message")

        if role in ("system", "user"):
            if isinstance(content, str):
                if role == "user" and not content.strip():
                    raise ValueError(f"Empty user message at position {index}")
            elif not isinstance(content, list):
                raise ValueError(
                    f"Invalid message content at position {index}: "
                    "expected a string or a list of parts"
                )
            saw_user = saw_user or role == "user"
        elif role == "assistant":
            if previous not in ("user", "tool"):
                raise ValueError(
                    f"Invalid conversation role order at position {index}: "
                    f"assistant after {previous}"
                )
            if content is not None and not isinstance(content, str):
                raise ValueError(
                    f"Invalid message content at position {index}: "
                    "expected a string"
                )
            calls_open = bool(message.get("tool_calls"))
            if not calls_open and not (content or "").strip():
                raise ValueError(
                    f"Assistant message at position {index} has neither "
                    "content nor tool_calls"
                )
        else:  # tool
            if previous not in ("assistant", "tool") or not calls_open:
                raise ValueError(
                    f"Tool message at position {index} answers no tool call"
                )
            if not isinstance(content, (str, list)):
                raise ValueError(
                    f"Invalid message content at position {index}: "
                    "expected a string or a list of parts"
                )

        if role != "tool" and role != "assistant":
            calls_open = False
        sent = {
            key: message[key]
            for key in LAST_TURN_MESSAGE_KEYS
            if message.get(key) is not None
        }
        if role == "assistant":
            sent["content"] = content or ""
            if sent.get("tool_calls"):
                sent["tool_calls"] = normalize_tool_calls(sent["tool_calls"])
            else:
                sent.pop("tool_calls", None)
        prompt.append(sent)

    if not saw_user:
        raise ValueError("Data does not contain a user message")
    if prompt[-1]["role"] not in ("user", "tool"):
        raise ValueError(
            "Conversation must end with a user or tool message, "
            f"got {prompt[-1]['role']}"
        )
    return prompt


def get_row_tools(data: Dict[str, Any]) -> List[Dict[str, Any]] | None:
    """Return the row's tool schemas as a list, or ``None`` when it has none."""
    tools = data.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools) if tools.strip() else None
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("tools must be a list of tool schemas")
    return tools or None


def validate_last_turn_input(data: Any) -> str | None:
    """Return why a row cannot go through --regen-last-turn, or ``None``."""
    if not isinstance(data, dict):
        return "Expected a JSON object"
    try:
        build_last_turn_prompt(get_row_messages(data))
        get_row_tools(data)
    except ValueError as exc:
        return str(exc)
    return None


def set_skipped(data: Any, error: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return {"status": "skipped", "error": error, "data": data}
    data["status"] = "skipped"
    data["error"] = error
    return data


def count_lines(path: str) -> int:
    with open(path, encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Re-generate training data using sglang model server"
    )

    # model related arguments
    model_group = parser.add_argument_group("model")
    model_group.add_argument("--model", type=str, required=True)
    model_group.add_argument(
        "--reasoning",
        choices=["none", "save", "disable"],
        default="none",
        help=(
            "Reasoning mode: 'none' for standard models, 'save' to store "
            "reasoning_content, or 'disable' to disable thinking via extra_body"
        ),
    )
    model_group.add_argument(
        "--is-gpt-oss",
        action="store_true",
        help="Whether the model is a GPT-OSS model",
    )

    # sampling params
    sampling_params_group = parser.add_argument_group("sampling parameters")
    sampling_params_group.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for sglang model server",
    )
    sampling_params_group.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top_p",
    )
    sampling_params_group.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling value sent via extra_body",
    )
    sampling_params_group.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Mapped to presence_penalty in the OpenAI API",
    )
    sampling_params_group.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum number of tokens (default: 4096)",
    )

    # optimization
    optimization_group = parser.add_argument_group("optimization")
    optimization_group.add_argument(
        "--concurrency",
        type=int,
        default=64,
        help="The number of requests to send to a single server concurrently, the total number of concurrent requests is concurrency * number of server addresses",
    )

    # data related arguments
    data_group = parser.add_argument_group("data")
    data_group.add_argument(
        "--input-file-path", type=str, required=True, help="Path to the input file"
    )
    data_group.add_argument(
        "--output-file-path", type=str, required=True, help="Path to the output file"
    )
    data_group.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="The number of samples to regenerate, if not provided, all samples will be regenerated",
    )
    data_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file, skip already processed samples",
    )
    data_group.add_argument(
        "--regen-last-turn",
        action="store_true",
        help=(
            "Keep each row's prefix (system/user/assistant tool calls/tool "
            "responses) and regenerate only the next assistant turn, sending "
            "the row's `tools`; see the module docstring"
        ),
    )
    data_group.add_argument(
        "--tool-choice",
        choices=["auto", "none"],
        default="auto",
        help=(
            "tool_choice sent with --regen-last-turn rows that declare tools. "
            "'auto' needs a server started with a tool-call parser and returns "
            "structured tool_calls; 'none' keeps the call as raw text in content"
        ),
    )
    data_group.add_argument(
        "--return-token-ids",
        action="store_true",
        help=(
            "With --regen-last-turn, store the prompt and completion token ids "
            "the server used (vLLM >= 0.10.2) under `regen_token_ids`"
        ),
    )

    # sglang server
    server_group = parser.add_argument_group("sglang server")
    server_group.add_argument(
        "--server-address",
        type=str,
        nargs="+",
        help="Server address and port for sglang model server",
    )
    return parser.parse_args()


def get_random_reasoning_effort() -> str:
    """Get a random reasoning effort level for the model with weighted probabilities."""
    # usage example: https://huggingface.co/openai/gpt-oss-20b/discussions/28
    # Reasoning effort levels with weights: LOW(4), MEDIUM(4), HIGH(2)
    reasoning_efforts = [
        "low",
        "medium",
        "high",
    ]
    weights = [4, 4, 2]
    return random.choices(reasoning_efforts, weights=weights, k=1)[0]


def compute_context_length(conversations: List[Dict[str, Any]]) -> int:
    """
    This is a rough estimate of the context length measured in untokenized
    tokens.
    """
    length = 0
    for message in conversations:
        content = message.get("content")
        if isinstance(content, str):
            # {"role": "assistant", "content": "Hi, how can I help?"}
            length += len(content.split())
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        length += len(text.split())
    return length


def build_query_kwargs(args, messages, max_tokens=None):
    effective_max_tokens = max_tokens if max_tokens is not None else args.max_tokens

    query_messages = messages
    if args.reasoning == "save":
        query_messages = []
        for message in messages:
            query_message = dict(message)
            if query_message.get("role") == "assistant":
                query_message.pop("reasoning_content", None)
            query_messages.append(query_message)

    query_kwargs = dict(
        model=args.model,
        messages=query_messages,
        max_tokens=effective_max_tokens,
        temperature=args.temperature,
        stream=False,
    )
    if args.top_p is not None:
        query_kwargs["top_p"] = args.top_p
    if args.repetition_penalty is not None:
        query_kwargs["presence_penalty"] = args.repetition_penalty
    extra_body = {}
    if args.top_k is not None:
        extra_body["top_k"] = args.top_k
    if args.reasoning == "disable":
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    elif args.reasoning == "save":
        extra_body["chat_template_kwargs"] = {"enable_thinking": True}
    if extra_body:
        query_kwargs["extra_body"] = extra_body
    if args.is_gpt_oss:
        query_kwargs["reasoning_effort"] = get_random_reasoning_effort()
    return query_kwargs


def _response_field(obj: Any, name: str) -> Any:
    """Read a field the OpenAI client may only keep in ``model_extra``."""
    value = getattr(obj, name, None)
    if value is None:
        model_extra = getattr(obj, "model_extra", None)
        if isinstance(model_extra, dict):
            value = model_extra.get(name)
    return value


def regenerate_last_turn(args, client, data, max_tokens=None) -> Dict[str, Any]:
    """Regenerate the assistant turn that follows the row's prefix."""
    try:
        prompt = build_last_turn_prompt(get_row_messages(data))
        tools = get_row_tools(data)
    except ValueError as exc:
        return set_skipped(data, str(exc))

    query_kwargs = build_query_kwargs(args, prompt, max_tokens)
    if tools:
        query_kwargs["tools"] = tools
        query_kwargs["tool_choice"] = args.tool_choice
    if args.return_token_ids:
        query_kwargs.setdefault("extra_body", {})["return_token_ids"] = True

    try:
        resp = client.chat.completions.create(**query_kwargs)
    except Exception as e:
        data["status"] = "error"
        data["error"] = str(e)
        return data

    choice = resp.choices[0]
    response_message = choice.message
    response_text = response_message.content
    if not isinstance(response_text, str):
        response_text = ""
    reasoning_content = extract_reasoning(response_message)
    try:
        tool_calls = (
            normalize_tool_calls(response_message.tool_calls)
            if getattr(response_message, "tool_calls", None)
            else []
        )
    except ValueError as exc:
        return set_skipped(data, f"Unusable tool call in the response: {exc}")

    if args.return_token_ids:
        prompt_ids = _response_field(resp, "prompt_token_ids")
        completion_ids = _response_field(choice, "token_ids")
        if not isinstance(prompt_ids, list) or not isinstance(completion_ids, list):
            data["status"] = "error"
            data["error"] = (
                "--return-token-ids: the server returned no prompt_token_ids / "
                "token_ids (needs vLLM >= 0.10.2)"
            )
            return data
        data["regen_token_ids"] = {"prompt": prompt_ids, "completion": completion_ids}

    # The server probe sends max_tokens=1 and expects a cut-off answer.
    if max_tokens is None:
        if getattr(choice, "finish_reason", None) == "length":
            return set_skipped(
                data, "Generation stopped at --max-tokens before the turn ended"
            )
        if not response_text.strip() and not tool_calls:
            data["status"] = "error"
            data["error"] = "Last-turn generation returned neither content nor tool_calls"
            return data
        if has_think_marker(response_text):
            return set_skipped(data, "Assistant content contains a thinking marker")
        if args.reasoning == "save":
            if not isinstance(reasoning_content, str) or not reasoning_content.strip():
                data["status"] = "error"
                data["error"] = "Reasoning generation requires non-empty reasoning_content"
                return data
            if has_think_marker(reasoning_content):
                return set_skipped(
                    data, "Reasoning response contains a residual thinking marker"
                )

    resp_msg = {"role": "assistant", "content": response_text}
    if args.reasoning == "save" and isinstance(reasoning_content, str):
        resp_msg["reasoning_content"] = reasoning_content
    if tool_calls:
        resp_msg["tool_calls"] = tool_calls

    data.pop("messages", None)
    data["conversations"] = prompt + [resp_msg]
    if tools:
        data["tools"] = tools
    data["status"] = "success"
    return data


def call_sglang(
    args,
    server_address: str,
    data: List[Dict[str, Any]],
    max_tokens=None,
) -> str:
    """Send a batch of prompts to sglang /v1/completions."""
    if OpenAI is None:
        raise ModuleNotFoundError(
            "dataset regeneration requires the OpenAI client; install "
            "SpecForge's data extra with `pip install 'specforge[data]'`"
        ) from _OPENAI_IMPORT_ERROR
    client = OpenAI(base_url=f"http://{server_address}/v1", api_key="None")

    if getattr(args, "regen_last_turn", False):
        return regenerate_last_turn(args, client, data, max_tokens)

    messages = data["conversations"]
    regenerated_messages = []

    # ignore data which starts with an assistant message
    if messages[0]["role"] == "assistant":
        data["status"] = "error"
        data["error"] = "Data starts with an assistant message"
        return data

    for message in messages:
        if message["role"] == "system":
            regenerated_messages.append(message)
        elif message["role"] == "assistant":
            continue
        elif message["role"] == "user":
            regenerated_messages.append(message)

            query_kwargs = build_query_kwargs(args, regenerated_messages, max_tokens)

            try:
                resp = client.chat.completions.create(**query_kwargs)
            except Exception as e:
                data["status"] = "error"
                data["error"] = str(e)
                return data
            response_text = resp.choices[0].message.content
            if args.reasoning == "disable" and (
                not isinstance(response_text, str)
                or not response_text.strip()
                or has_think_marker(response_text)
            ):
                return set_skipped(
                    data,
                    "Non-reasoning assistant response is empty or contains a thinking marker",
                )
            resp_msg = {
                "role": "assistant",
                "content": response_text,
            }
            if args.reasoning == "save":
                response_message = resp.choices[0].message
                reasoning_content = extract_reasoning(response_message)
                if max_tokens is None and (
                    not isinstance(response_text, str)
                    or not response_text.strip()
                    or not isinstance(reasoning_content, str)
                    or not reasoning_content.strip()
                ):
                    data["status"] = "error"
                    data["error"] = (
                        "Reasoning generation requires non-empty assistant content "
                        "and reasoning_content"
                    )
                    return data
                if max_tokens is None and (
                    has_think_marker(response_text)
                    or has_think_marker(reasoning_content)
                ):
                    return set_skipped(
                        data,
                        "Reasoning response contains a residual thinking marker",
                    )
                resp_msg["reasoning_content"] = reasoning_content
            regenerated_messages.append(resp_msg)
        else:
            data["status"] = "error"
            data["error"] = f"Invalid message role: {message['role']}"
            return data
    data["conversations"] = regenerated_messages
    data["status"] = "success"
    return data


def main():
    # Parse command line arguments
    args = parse_arguments()

    # Validate parameters
    if not (0.0 <= args.temperature <= 1.0):
        raise ValueError("Temperature must be between 0.0 and 1.0")

    if args.max_tokens <= 0:
        raise ValueError("Max tokens must be greater than 0")

    if args.return_token_ids and not args.regen_last_turn:
        raise ValueError("--return-token-ids is only supported with --regen-last-turn")

    print(f"Configuration:")
    print(f"  Model path: {args.model}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  Temperature: {args.temperature}")
    print(f"  API URL: {args.server_address}")
    print(f"  Input file: {args.input_file_path}")
    print(f"  Output file: {args.output_file_path}")
    print(f"  Resume mode: {args.resume}")
    print(f"  Regenerate last turn only: {args.regen_last_turn}")
    print("-" * 50)
    total_lines = count_lines(args.input_file_path)

    skip_lines = 0
    error_file_path = args.output_file_path.replace(".jsonl", "_error.jsonl")
    skipped_file_path = args.output_file_path.replace(".jsonl", "_skipped.jsonl")

    if args.resume and os.path.exists(args.output_file_path):
        existing_success = count_lines(args.output_file_path)
        existing_error = 0
        if os.path.exists(error_file_path):
            existing_error = count_lines(error_file_path)
        existing_skipped = 0
        if os.path.exists(skipped_file_path):
            existing_skipped = count_lines(skipped_file_path)
        skip_lines = existing_success + existing_error + existing_skipped
        print(f"Resume mode enabled:")
        print(f"  Found {existing_success} successful samples in output file")
        print(f"  Found {existing_error} error samples in error file")
        print(f"  Found {existing_skipped} skipped samples in skipped file")
        print(f"  Skipping first {skip_lines} input samples")
        print("-" * 50)

        if skip_lines >= total_lines:
            print(f"All {total_lines} samples already processed. Nothing to do.")
            return

    # test all server addresses
    valid_server_addresses = []
    for server_address in args.server_address:
        dummy_data = dict(
            conversations=[{"role": "user", "content": "Hello, how are you?"}]
        )
        result = call_sglang(
            args,
            server_address,
            dummy_data,
            max_tokens=1,
        )
        if result is not None and result.get("status") == "success":
            valid_server_addresses.append(server_address)
        else:
            reason = result.get("error") if isinstance(result, dict) else None
            print(f"Server {server_address} is not available: {reason}")

    if len(valid_server_addresses) == 0:
        raise ValueError("No server address is available")
    print(
        f"Using {len(valid_server_addresses)} server addresses: {valid_server_addresses}"
    )
    print("-" * 50)

    # Determine file open mode based on resume flag
    file_mode = "a" if (args.resume and skip_lines > 0) else "w"
    print(
        f"Regenerating dataset and saving the output to {args.output_file_path} and error log to {error_file_path}"
    )
    print(
        f"File open mode: {file_mode} ({'append' if file_mode == 'a' else 'overwrite'})"
    )
    print("-" * 50)
    context_token_sum = 0
    context_token_min = None
    context_token_max = 0
    success_samples = 0
    error_samples = 0
    skipped_samples = 0
    submitted_samples = 0

    # Create progress bar
    with (
        open(args.input_file_path, "r") as input_file,
        open(args.output_file_path, file_mode) as output_file_handle,
        open(error_file_path, file_mode) as error_file_handle,
        open(skipped_file_path, file_mode, encoding="utf-8") as skipped_file_handle,
    ):
        executor = ThreadPoolExecutor(
            max_workers=args.concurrency * len(valid_server_addresses)
        )
        waiting_queue = {
            server_address: [] for server_address in valid_server_addresses
        }
        pbar = tqdm(total=total_lines, desc="Processing", initial=skip_lines)
        start_server_index = 0

        if skip_lines > 0:
            print(f"Skipping {skip_lines} already processed samples...")
            for _ in range(skip_lines):
                next(input_file, None)
            print(f"Resuming from sample {skip_lines + 1}")

        for line in input_file:
            if args.num_samples is not None and submitted_samples >= args.num_samples:
                break

            data = json.loads(line.strip())
            invalid_reason = (
                validate_last_turn_input(data)
                if args.regen_last_turn
                else validate_regen_input(data)
            )
            if invalid_reason is not None:
                skipped_file_handle.write(
                    json.dumps(set_skipped(data, invalid_reason), ensure_ascii=False)
                    + "\n"
                )
                skipped_samples += 1
                pbar.update(1)
                continue

            # find server address with the least waiting requests
            server_address = valid_server_addresses[start_server_index]
            start_server_index = (start_server_index + 1) % len(valid_server_addresses)

            # submit prompt to sglang
            while len(waiting_queue[server_address]) >= args.concurrency:
                finished_on_request = False
                # check if any future is done, if so, write the result to the output file
                for req_future in waiting_queue[server_address]:
                    if req_future.done():
                        regen_data = req_future.result()

                        if regen_data["status"] == "error":
                            error_file_handle.write(
                                json.dumps(regen_data, ensure_ascii=False) + "\n"
                            )
                            error_samples += 1
                        elif regen_data["status"] == "skipped":
                            skipped_file_handle.write(
                                json.dumps(regen_data, ensure_ascii=False) + "\n"
                            )
                            skipped_samples += 1
                        else:
                            ctx_len = compute_context_length(
                                regen_data.get("conversations", [])
                            )
                            context_token_sum += ctx_len
                            if context_token_min is None:
                                context_token_min = ctx_len
                            else:
                                context_token_min = min(context_token_min, ctx_len)
                            context_token_max = max(context_token_max, ctx_len)

                            output_file_handle.write(
                                json.dumps(regen_data, ensure_ascii=False) + "\n"
                            )
                            success_samples += 1
                        waiting_queue[server_address].remove(req_future)
                        finished_on_request = True

                if finished_on_request:
                    break

            req_future = executor.submit(
                call_sglang,
                args,
                server_address,
                data,
            )
            waiting_queue[server_address].append(req_future)
            submitted_samples += 1
            pbar.update(1)

        # deal with all the remaining requests
        for server_address, waiting_queue_items in waiting_queue.items():
            for req_future in waiting_queue_items:
                regen_data = req_future.result()
                if regen_data["status"] == "error":
                    error_file_handle.write(
                        json.dumps(regen_data, ensure_ascii=False) + "\n"
                    )
                    error_samples += 1
                elif regen_data["status"] == "skipped":
                    skipped_file_handle.write(
                        json.dumps(regen_data, ensure_ascii=False) + "\n"
                    )
                    skipped_samples += 1
                else:
                    ctx_len = compute_context_length(
                        regen_data.get("conversations", [])
                    )
                    context_token_sum += ctx_len
                    if context_token_min is None:
                        context_token_min = ctx_len
                    else:
                        context_token_min = min(context_token_min, ctx_len)
                    context_token_max = max(context_token_max, ctx_len)

                    output_file_handle.write(
                        json.dumps(regen_data, ensure_ascii=False) + "\n"
                    )
                    success_samples += 1

    print(f"\nProcessing completed!")
    if success_samples > 0:
        avg_len = context_token_sum / success_samples
        print("Context length statistics (token count over conversations):")
        print(f"Number of successful examples: {success_samples}")
        print(f"Shortest context length: {context_token_min}")
        print(f"Longest context length: {context_token_max}")
        print(f"Average context length: {avg_len:.2f}")
    else:
        print("No successful examples to compute context length statistics.")

    total_processed = success_samples + error_samples + skipped_samples
    if skip_lines > 0:
        print(f"\nResume processing completed!")
        print(f"  Previously processed: {skip_lines}")
        print(
            f"  Newly processed: {total_processed} "
            f"({success_samples} success, {error_samples} failed, "
            f"{skipped_samples} skipped)"
        )
        print(f"  Total: {skip_lines + total_processed}")
    else:
        print(
            f"\nProcessing completed! {success_samples} samples regenerated, "
            f"{error_samples} samples failed, {skipped_samples} samples skipped."
        )


if __name__ == "__main__":
    main()
