import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from scripts.evaluate_agent_distill import (
    Measure,
    check_call,
    compare_passes,
    evaluate_pass,
    load_pass,
    repeated_ngram_fraction,
    tool_schemas,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["query"],
            },
        },
    }
]
PROMPT = [{"role": "system", "content": "agent"}, {"role": "user", "content": "巴黎天气怎么样？"}]


def call_row(rid, arguments, split_type="tool_call"):
    return {
        "id": rid,
        "status": "success",
        "split_type": split_type,
        "tools": TOOLS,
        "conversations": PROMPT
        + [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "need to search",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "search", "arguments": json.dumps(arguments)},
                    }
                ],
            }
        ],
    }


def answer_row(rid, content, reasoning="summarize", split_type="final_answer"):
    return {
        "id": rid,
        "status": "success",
        "split_type": split_type,
        "tools": TOOLS,
        "conversations": PROMPT
        + [{"role": "assistant", "content": content, "reasoning_content": reasoning}],
    }


def args(**overrides):
    values = dict(max_tokens=None, loop_threshold=0.3, examples=5)
    values.update(overrides)
    return SimpleNamespace(**values)


class TestToolCallChecks(TestCase):
    def setUp(self):
        self.schemas = tool_schemas(json.dumps(TOOLS))

    def test_valid_call_has_no_problem(self):
        self.assertEqual(check_call("search", {"query": "Paris", "limit": 3}, self.schemas), [])

    def test_schema_violations(self):
        self.assertEqual(check_call("browse", {}, self.schemas), ["unknown_tool"])
        self.assertIn("missing_required", check_call("search", {"limit": 3}, self.schemas))
        self.assertIn("unknown_parameter", check_call("search", {"query": "x", "page": 2}, self.schemas))
        self.assertIn("type_mismatch", check_call("search", {"query": "x", "limit": "3"}, self.schemas))
        # bool is an int in Python but not a JSON integer
        self.assertIn("type_mismatch", check_call("search", {"query": "x", "limit": True}, self.schemas))

    def test_python_literal_values_are_flagged(self):
        self.assertIn("python_literal", check_call("search", {"query": None}, self.schemas))


class TestEvaluatePass(TestCase):
    def test_counts_types_choices_and_findings(self):
        rows = {
            "success": [
                call_row("a", {"query": "Paris"}),
                call_row("b", {"limit": 2}),  # missing required
                answer_row("c", "明天巴黎有雨，最高十四度，适合去卢浮宫这样的室内场馆参观游览。"),
                answer_row("d", "It will rain in Paris tomorrow, so an indoor museum is a good plan."),
                answer_row("e", "重复的句子。" * 60, split_type="tool_call"),
                answer_row("f", "答案在这里，内容足够长用于语言判断的阈值测试。", reasoning=""),
            ],
            "error": [{"id": "g", "error": "context length 40000 exceeds 32768"}],
            "skipped": [{"id": "h", "error": "Generation stopped at --max-tokens"}],
        }

        report, lengths = evaluate_pass("t0", rows, {"a", "b", "c", "d", "e", "f", "g", "h", "z"}, Measure(None), args())

        self.assertEqual((report["success"], report["error"], report["skipped"]), (6, 1, 1))
        self.assertEqual(report["missing_prompts"], 1)
        self.assertEqual(report["turn_types"], {"tool_call": 2, "final_answer": 4})
        self.assertEqual(report["vs_original_choice"]["tool_call->final_answer"], 1)
        self.assertEqual(report["tool_calls"]["rows_with_invalid_call"], 1)
        self.assertEqual(report["examples"]["missing_required"], ["b"])
        self.assertEqual(report["examples"]["repetition_loop"], ["e"])
        self.assertEqual(report["examples"]["language_mismatch"], ["d"])
        self.assertEqual(report["empty_reasoning"], 1)
        self.assertEqual(len(lengths), 6)
        self.assertEqual(report["error_reasons"][0][0], "context length N exceeds N")

    def test_repetition_fraction_separates_loops_from_text(self):
        self.assertGreater(repeated_ngram_fraction("same sentence again. " * 50), 0.8)
        self.assertLess(repeated_ngram_fraction(" ".join(str(i) for i in range(400))), 0.05)


class TestAcrossPasses(TestCase):
    def test_identical_and_differing_turns(self):
        t0 = {"a": call_row("a", {"query": "Paris"}), "c": answer_row("c", "Rain tomorrow.")}
        s1 = {"a": call_row("a", {"query": "Paris"}), "c": answer_row("c", "Sunny all week.")}

        stats = compare_passes({"t0": t0, "s1": s1})["t0 vs s1"]

        self.assertEqual(stats["shared"], 2)
        self.assertEqual(stats["identical_turn"], 0.5)
        self.assertEqual(stats["same_tool_call"], 1.0)
        self.assertEqual(stats["same_turn_type"], 1.0)


class TestLoadPass(TestCase):
    def test_glob_sorts_rows_by_file_suffix(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "agent_t0_part_001.jsonl").write_text(json.dumps(answer_row("a", "x")) + "\n")
            (out / "agent_t0_part_001_error.jsonl").write_text(json.dumps({"id": "b"}) + "\n")
            (out / "agent_t0_part_002_skipped.jsonl").write_text(json.dumps({"id": "c"}) + "\n")

            rows = load_pass(str(out / "agent_t0_part_*.jsonl"))

        self.assertEqual([len(rows[k]) for k in ("success", "error", "skipped")], [1, 1, 1])
