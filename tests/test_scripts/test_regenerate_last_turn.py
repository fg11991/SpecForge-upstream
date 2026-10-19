import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.build_agent_distill_prompts import cut_points
from scripts.check_chat_format_consistency import classify
from scripts.regenerate_train_data import (
    build_last_turn_prompt,
    call_sglang,
    validate_last_turn_input,
)
from specforge.data.parse import ThinkingParser
from specforge.data.template import TEMPLATE_REGISTRY

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "web search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
    }
]


def trajectory():
    return [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "original model's reasoning",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": {"query": "Paris"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny, 21C"},
        {"role": "assistant", "content": "It is sunny."},
    ]


def make_args(**overrides):
    args = dict(
        model="qwen38",
        max_tokens=64,
        temperature=0,
        top_p=None,
        repetition_penalty=None,
        top_k=None,
        reasoning="save",
        is_gpt_oss=False,
        regen_last_turn=True,
        tool_choice="auto",
        return_token_ids=False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def fake_client(message, finish_reason="stop", calls=None, **response_fields):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=message,
                finish_reason=finish_reason,
                token_ids=response_fields.pop("token_ids", None),
            )
        ],
        **response_fields,
    )

    def create(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        return response

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class TestBuildLastTurnPrompt(TestCase):
    def test_drops_reference_answer_and_history_reasoning(self):
        prompt = build_last_turn_prompt(trajectory())

        self.assertEqual([m["role"] for m in prompt], ["system", "user", "assistant", "tool"])
        call_turn = prompt[2]
        self.assertNotIn("reasoning_content", call_turn)
        self.assertEqual(call_turn["content"], "")
        arguments = call_turn["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(arguments, str)
        self.assertEqual(json.loads(arguments), {"query": "Paris"})
        self.assertEqual(prompt[3]["tool_call_id"], "call_1")

    def test_rejects_tool_message_without_a_call(self):
        rows = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "plain answer"},
            {"role": "tool", "content": "orphan"},
        ]
        with self.assertRaisesRegex(ValueError, "answers no tool call"):
            build_last_turn_prompt(rows)

    def test_rejects_unparseable_arguments_and_bad_order(self):
        broken = trajectory()
        broken[2]["tool_calls"][0]["function"]["arguments"] = "{not json"
        self.assertIsNotNone(validate_last_turn_input({"messages": broken}))
        self.assertEqual(
            validate_last_turn_input(
                {
                    "conversations": [
                        {"role": "assistant", "content": "hi"},
                        {"role": "user", "content": "q"},
                    ]
                }
            ),
            "Data starts with an assistant message",
        )

    def test_accepts_openai_messages_key_and_string_tools(self):
        row = {"messages": trajectory(), "tools": json.dumps(TOOLS)}
        self.assertIsNone(validate_last_turn_input(row))


class TestRegenerateLastTurn(TestCase):
    def run_row(self, row, message, args=None, **client_kwargs):
        calls = []
        client = fake_client(message, calls=calls, **client_kwargs)
        with patch("scripts.regenerate_train_data.OpenAI", return_value=client):
            result = call_sglang(args or make_args(), "localhost:8900", row)
        return result, calls

    def test_tool_call_turn_is_saved_structured_and_tools_are_sent(self):
        row = {"id": "r1", "messages": trajectory()[:2], "tools": TOOLS}
        message = SimpleNamespace(
            content=None,
            reasoning="need to search",
            tool_calls=[
                SimpleNamespace(
                    id="chatcmpl-tool-1",
                    type="function",
                    function=SimpleNamespace(name="search", arguments='{"query": "Paris"}'),
                )
            ],
        )

        result, calls = self.run_row(row, message)

        self.assertEqual(result["status"], "success")
        self.assertEqual(calls[0]["tools"], TOOLS)
        self.assertEqual(calls[0]["tool_choice"], "auto")
        self.assertNotIn("messages", result)
        last = result["conversations"][-1]
        self.assertEqual(last["content"], "")
        self.assertEqual(last["reasoning_content"], "need to search")
        self.assertEqual(last["tool_calls"][0]["function"]["name"], "search")
        self.assertEqual(
            json.loads(last["tool_calls"][0]["function"]["arguments"]), {"query": "Paris"}
        )

    def test_final_answer_after_tool_response_keeps_the_prefix_as_sent(self):
        row = {"conversations": trajectory(), "tools": TOOLS}
        message = SimpleNamespace(
            content="Sunny, 21C.", reasoning_content="summarize", tool_calls=None
        )

        result, calls = self.run_row(row, message)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["conversations"][:-1], calls[0]["messages"])
        self.assertEqual(result["conversations"][-1]["content"], "Sunny, 21C.")

    def test_truncated_generation_is_skipped(self):
        row = {"conversations": trajectory()[:2]}
        message = SimpleNamespace(content="half", reasoning_content="r", tool_calls=None)

        result, _ = self.run_row(row, message, finish_reason="length")

        self.assertEqual(result["status"], "skipped")
        self.assertIn("--max-tokens", result["error"])

    def test_token_ids_are_stored_or_reported_missing(self):
        row = {"conversations": trajectory()[:2]}
        message = SimpleNamespace(content="answer", reasoning_content="r", tool_calls=None)
        args = make_args(return_token_ids=True)

        result, calls = self.run_row(
            dict(row), message, args=args, prompt_token_ids=[1, 2], token_ids=[3, 4]
        )
        self.assertEqual(calls[0]["extra_body"]["return_token_ids"], True)
        self.assertEqual(result["regen_token_ids"], {"prompt": [1, 2], "completion": [3, 4]})

        result, _ = self.run_row(dict(row), message, args=args)
        self.assertEqual(result["status"], "error")
        self.assertIn("token_ids", result["error"])


class TestCutPoints(TestCase):
    def test_every_assistant_turn_is_a_cut_point(self):
        self.assertEqual(
            cut_points({"messages": trajectory()}),
            [(2, "tool_call"), (4, "final_answer")],
        )

    def test_trajectory_ending_on_a_tool_response_uses_assistant_content(self):
        record = {"messages": trajectory()[:4], "assistant_content": "It is sunny."}
        self.assertEqual(cut_points(record), [(2, "tool_call"), (4, "final_answer")])
        record["assistant_content"] = ""
        self.assertEqual(cut_points(record), [(2, "tool_call")])


class _StubTokenizer:
    pad_token_id = 0
    unk_token_id = 0


class TestLastTurnHazards(TestCase):
    def test_python_literal_arguments_are_flagged_on_the_supervised_turn_only(self):
        parser = ThinkingParser(_StubTokenizer(), TEMPLATE_REGISTRY.get("qwen3.8"))
        messages = trajectory()[:4] + [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "r",
                "tool_calls": [
                    {"function": {"name": "search", "arguments": {"exact": True}}}
                ],
            }
        ]
        rendered = "<|im_start|>assistant\n<think>\nr\n</think>\n\n<|im_end|>\n"

        found = classify(messages, rendered, parser, last_turn=True)
        self.assertIn("tool_call_python_literal", found)
        self.assertNotIn("multi_turn_history_dropped", found)

        messages[-1]["tool_calls"][0]["function"]["arguments"] = {"query": "x"}
        self.assertNotIn(
            "tool_call_python_literal", classify(messages, rendered, parser, last_turn=True)
        )
