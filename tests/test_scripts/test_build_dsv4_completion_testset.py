import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import build_dsv4_completion_testset as mod
from specforge.data import encoding_dsv4 as enc

SPECIALS = [
    enc.bos_token,
    enc.eos_token,
    enc.USER_SP_TOKEN,
    enc.ASSISTANT_SP_TOKEN,
    enc.thinking_start_token,
    enc.thinking_end_token,
]
SPLIT = re.compile("(" + "|".join(map(re.escape, SPECIALS)) + ")")


class CharTokenizer:
    """One token per special token, one per other character."""

    name = "CharTokenizer"

    def __init__(self, adds_bos=False):
        self.adds_bos = adds_bos
        self.vocab = {s: i for i, s in enumerate(SPECIALS)}

    def _ids(self, text):
        ids = []
        for piece in SPLIT.split(text):
            if piece in self.vocab:
                ids.append(self.vocab[piece])
            else:
                ids.extend(1000 + ord(c) for c in piece)
        return ids

    def encode_batch(self, texts, add_special_tokens):
        prefix = [0] if (add_special_tokens and self.adds_bos) else []
        return [prefix + self._ids(t) for t in texts]

    def token_id(self, token):
        ids = self._ids(token)
        return ids[0] if len(ids) == 1 else None

    def self_check(self, samples):
        pass


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_alarm",
            "description": "查询告警",
            "parameters": {"type": "object", "properties": {"ne": {"type": "string"}}},
        },
    }
]


def convo(answer, **extra):
    return {"messages": [
        {"role": "system", "content": "你是电信专家。"},
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": answer},
    ], "images": [], **extra}


def tool_convo(answer_len):
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "查一下 NE1 的告警 /think"},
            {
                "role": "assistant",
                "content": "<think>\n先查告警\n</think>\n\n<tool_call>\n"
                '{"name": "query_alarm", "arguments": {"ne": "NE1"}}\n</tool_call>',
            },
            {"role": "tool", "content": "{\"alarms\": 3}"},
            {"role": "assistant", "content": "<think>\n分析结果\n</think>\n\n" + "答" * answer_len},
            {"role": "user", "content": "trailing user message"},
        ],
        "tools": TOOLS,
    }


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class BuildTestsetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        base = Path(self.tmp.name)
        self.domain = base / "L1-领域能力"
        self.general = base / "质检后数据_0904"
        self.out = base / "out"
        # Boundary: content only, so target tokens == answer length.
        write_jsonl(self.domain / "中文/云核React/React_总体规划_zh.jsonl", [
            convo("a" * 100),
            convo("b" * 101),
            {"messages": [{"role": "user", "content": "no answer"}]},
            convo("c" * 150, images=["x.png"]),
        ])
        write_jsonl(self.domain / "many.jsonl", [convo(f"{i:03d}" + "x" * 120) for i in range(20)])
        write_jsonl(self.domain / "tools.jsonl", [tool_convo(120)])
        write_jsonl(self.general / "电信通用数据/中文/复杂任务规划_zh_298_SFT.jsonl", [convo("t" * 200)])
        write_jsonl(self.general / "历史通用数据/h.jsonl", [convo("h" * 200)])
        write_jsonl(self.general / "开源数据/o.jsonl", [convo("o" * 200)])
        (self.domain / "notes.txt").write_text("ignored", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra, tokenizer=None, name="t"):
        argv = [
            "--domain-roots", str(self.domain),
            "--general-root", str(self.general),
            "--output-dir", str(self.out),
            "--output-name", name,
            "--workers", "4",
            *extra,
        ]
        report = mod.main(argv, tokenizer=tokenizer or CharTokenizer())
        return report

    def outputs(self, name, label):
        return read_jsonl(self.out / f"{name}_{label}.jsonl")

    def test_boundary_sampling_categories_and_filters(self):
        report = self.run_main()
        rows = self.outputs("t", "thinking")
        by_cat = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
            self.assertEqual(set(r), {"id", "category", "turns"})
            self.assertEqual(len(r["turns"]), 1)
        self.assertEqual(len(by_cat["中文/云核React/React_总体规划_zh.jsonl"]), 1)
        self.assertTrue(by_cat["中文/云核React/React_总体规划_zh.jsonl"][0]["id"].endswith("#L2"))
        self.assertEqual(len(by_cat["many.jsonl"]), 8)
        self.assertIn("电信通用数据/中文/复杂任务规划_zh_298_SFT.jsonl", by_cat)
        self.assertNotIn("历史通用数据/h.jsonl", by_cat)
        self.assertFalse(any("开源数据" in c for c in by_cat))
        reasons = report["filter_reasons"]
        self.assertEqual(reasons["target_tokens_le_100"], 1)
        self.assertEqual(reasons["no_assistant"], 1)
        self.assertEqual(reasons["has_images"], 1)
        self.assertEqual(len(rows), len({r["id"] for r in rows}))

    def test_historical_general_flag(self):
        self.run_main("--include-historical-general")
        cats = {r["category"] for r in self.outputs("t", "thinking")}
        self.assertIn("历史通用数据/h.jsonl", cats)
        self.assertFalse(any("开源数据" in c for c in cats))

    def test_sampling_is_reproducible_across_worker_counts(self):
        self.run_main(name="a")
        self.run_main("--workers", "1", name="b")
        self.assertEqual(self.outputs("a", "no_thinking"), self.outputs("b", "no_thinking"))
        self.run_main("--seed", "7", name="c")
        many = lambda n: [r["id"] for r in self.outputs(n, "thinking") if r["category"] == "many.jsonl"]
        self.assertNotEqual(many("a"), many("c"))

    def test_no_leak_and_mode_tails(self):
        self.run_main()
        thinking = {r["id"]: r["turns"][0] for r in self.outputs("t", "thinking")}
        chat = {r["id"]: r["turns"][0] for r in self.outputs("t", "no_thinking")}
        self.assertEqual(thinking.keys(), chat.keys())
        for key, prompt in thinking.items():
            self.assertTrue(prompt.startswith(enc.bos_token))
            self.assertTrue(prompt.endswith("<｜Assistant｜><think>"))
            self.assertTrue(chat[key].endswith("<｜Assistant｜></think>"))
            self.assertNotEqual(prompt, chat[key])
            self.assertNotIn("x" * 50, prompt)
            self.assertNotIn(enc.eos_token + enc.USER_SP_TOKEN + "trailing", prompt)

    def test_tool_history_is_kept_in_dsml(self):
        self.run_main()
        meta = {m["id"]: m for m in read_jsonl(self.out / "t_samples_meta.jsonl")}
        tool_id = next(k for k in meta if "tools.jsonl" in k)
        prompt = next(r for r in self.outputs("t", "thinking") if r["id"] == tool_id)["turns"][0]
        # vLLM placement: a tool-only system message ahead of the system prompt.
        self.assertTrue(prompt.startswith(enc.bos_token + "\n\n## Tools"))
        self.assertIn('"name": "query_alarm"', prompt)
        self.assertIn('<｜DSML｜invoke name="query_alarm">', prompt)
        self.assertIn('<｜DSML｜parameter name="ne" string="true">NE1</｜DSML｜parameter>', prompt)
        self.assertIn('<tool_result>{"alarms": 3}</tool_result>', prompt)
        self.assertNotIn("<tool_call>", prompt)
        # Tools declared → the encoder keeps earlier reasoning in thinking mode.
        self.assertIn("先查告警</think>", prompt)
        self.assertNotIn("分析结果", prompt)
        self.assertIn("/think", prompt)  # Qwen switch is plain text, kept
        chat = next(r for r in self.outputs("t", "no_thinking") if r["id"] == tool_id)["turns"][0]
        self.assertNotIn("先查告警", chat)
        self.assertIn('<｜DSML｜invoke name="query_alarm">', chat)
        info = meta[tool_id]
        self.assertEqual(info["history_user_turns"], 1)
        self.assertEqual(info["history_messages"], 4)
        self.assertEqual(info["history_tool_calls"], 1)
        self.assertEqual(info["trailing_messages_dropped"], 1)
        self.assertEqual(info["target_tokens"], len("分析结果") + 120)

    def test_default_mode_resolution(self):
        self.run_main("--mode", "default", name="d")
        self.assertTrue((self.out / "d_default-chat.jsonl").exists())
        self.run_main("--mode", "default", "--server-default-chat-template-kwargs",
                      '{"thinking": true}', name="e")
        rows = self.outputs("e", "default-thinking")
        self.assertTrue(all(r["turns"][0].endswith("<think>") for r in rows))
        self.run_main("--mode", "default", "--reasoning-effort", "max", name="f")
        rows = self.outputs("f", "default-thinking")
        self.assertTrue(all(r["turns"][0].startswith(enc.bos_token + "Reasoning Effort: Absolute") for r in rows))

    def test_effort_semantics(self):
        self.run_main("--mode", "thinking", "--reasoning-effort", "high", name="v")
        self.assertTrue(all(
            r["turns"][0].startswith(enc.bos_token + "你是") for r in self.outputs("v", "thinking")
            if "tools" not in r["category"]
        ))
        self.run_main("--mode", "thinking", "--reasoning-effort", "max",
                      "--effort-semantics", "official-0731", name="o")
        self.assertTrue(all(
            r["turns"][0].startswith(enc.bos_token + "Reasoning Effort: Beyond maximum")
            for r in self.outputs("o", "thinking")
        ))

    def test_bos_alignment_and_prompt_tokens(self):
        self.run_main(tokenizer=CharTokenizer(adds_bos=True), name="b")
        rows = self.outputs("b", "thinking")
        self.assertTrue(all(not r["turns"][0].startswith(enc.bos_token) for r in rows))
        meta = read_jsonl(self.out / "b_samples_meta.jsonl")
        tok = CharTokenizer(adds_bos=True)
        for m, r in zip(meta, rows):
            self.assertEqual(m["modes"]["thinking"]["prompt_tokens"],
                             len(tok.encode_batch(r["turns"], True)[0]))
            self.assertEqual(m["modes"]["thinking"]["leading_bos_tokens"], 1)

    def test_overwrite_guard_and_output_location(self):
        self.run_main()
        with self.assertRaises(SystemExit):
            self.run_main()
        self.run_main("--overwrite")
        with self.assertRaises(SystemExit):
            mod.main(["--domain-roots", str(self.domain), "--general-root", "",
                      "--output-dir", str(self.domain / "out")], tokenizer=CharTokenizer())


class NormalizeTest(unittest.TestCase):
    def opts(self, **kw):
        args = mod.build_parser().parse_args(["--output-dir", "x"])
        for k, v in kw.items():
            setattr(args, k, v)
        return args

    def test_rejections_are_explicit(self):
        from collections import Counter
        bad = [
            ({"messages": [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": "<tool_call>not json</tool_call>"}]},
             "bad_inline_tool_call"),
            ({"messages": [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": "x", "tool_calls": [
                               {"type": "function", "function": {"name": "f", "arguments": "[1]"}}]}]},
             "bad_tool_call_arguments"),
            ({"messages": [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": "a<think>r</think>b"}]},
             "bad_inline_think"),
            ({"messages": [{"role": "user", "content": "q"}, {"role": "function", "content": "x"}]},
             "unsupported_role"),
            ({"messages": [{"role": "user", "content": "q"}], "tools": [{"foo": 1}]},
             "bad_tools_definition"),
            ({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                           {"role": "assistant", "content": "b"}]},
             "history_ends_with_assistant"),
        ]
        for record, reason in bad:
            with self.assertRaises(mod.RecordRejected) as ctx:
                mod.normalize_record(record, self.opts(), Counter())
            self.assertEqual(ctx.exception.reason, reason, record)

    def test_qwen_system_tools_and_tool_response(self):
        from collections import Counter
        system = (
            "你是助手。\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + json.dumps(TOOLS[0], ensure_ascii=False)
            + "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )
        record = {"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "query_alarm", "arguments": {"ne": "A"}}\n</tool_call>'},
            {"role": "user", "content": "<tool_response>\nok\n</tool_response>"},
            {"role": "assistant", "content": "done"},
        ]}
        stats = Counter()
        sample = mod.normalize_record(record, self.opts(), stats)
        self.assertEqual(sample.tools, TOOLS)
        self.assertEqual(sample.history[0]["content"], "你是助手。")
        self.assertEqual([m["role"] for m in sample.history], ["system", "user", "assistant", "tool"])
        self.assertEqual(sample.info["history_user_turns"], 1)
        self.assertEqual(stats["system_tools_text_extracted"], 1)
        kept = mod.normalize_record(record, self.opts(system_tools_text="keep"), Counter())
        self.assertEqual(kept.tools, [])
        self.assertIn("<tools>", kept.history[0]["content"])


if __name__ == "__main__":
    unittest.main()
