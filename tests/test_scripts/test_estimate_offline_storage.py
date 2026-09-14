"""estimate_offline_storage replays prepare_hidden_states and sizes its output."""

import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from datasets import Dataset, concatenate_datasets

from scripts.estimate_offline_storage import (
    FeatureLayout,
    analyze_row,
    captured_sample_lengths,
    feature_storage,
    parse_args,
    run,
)
from specforge.data.preprocessing import preprocess_conversations
from specforge.data.template import TEMPLATE_REGISTRY


class _CharTokenizer:
    pad_token_id = 0
    unk_token_id = 0

    def __call__(self, text, max_length=None, **kwargs):
        ids = self.encode(text, max_length=max_length)
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def encode(self, text, add_special_tokens=False, truncation=True, max_length=None):
        ids = [ord(c) for c in text]
        return ids if max_length is None else ids[:max_length]


STACK = (_CharTokenizer(), TEMPLATE_REGISTRY.get("deepseek-v4"), preprocess_conversations)
OPTIONS = dict(
    train_only_last_turn=False,
    max_tokens=None,
    overlength="drop",
    max_length=1 << 20,
    minimum_valid_tokens=None,
    keep_untrainable=False,
    write_output=True,
)


def _row(*answers, key="conversations"):
    messages = []
    for index, answer in enumerate(answers):
        messages += [
            {"role": "user", "content": f"Q{index}"},
            {"role": "assistant", "content": answer},
        ]
    return json.dumps({"id": "x", key: messages})


def _length(line, **options):
    return analyze_row(STACK, line, **{**OPTIONS, **options}).full_tokens


class AnalyzeRowTest(unittest.TestCase):
    def test_counts_rendered_and_supervised_tokens(self):
        result = analyze_row(STACK, _row("hello"), **OPTIONS)

        self.assertEqual("kept", result.status)
        self.assertTrue(result.trainable)
        # "hello" plus the end-of-sentence token, one token per character.
        self.assertEqual(len("hello<｜end▁of▁sentence｜>"), result.supervised)
        self.assertEqual(result.full_tokens, result.tokens)

    def test_over_length_rows_are_dropped(self):
        line = _row("short", "a much longer second answer")

        result = analyze_row(STACK, line, **{**OPTIONS, "max_tokens": _length(line) - 1})

        self.assertEqual("dropped_length", result.status)
        self.assertIsNone(result.line)

    def test_truncate_keeps_the_last_assistant_that_fits(self):
        line = _row("one", "two", "three", key="messages")
        two_turns = _row("one", "two", key="messages")

        result = analyze_row(
            STACK,
            line,
            **{**OPTIONS, "max_tokens": _length(two_turns), "overlength": "truncate"},
        )

        self.assertEqual("truncated", result.status)
        self.assertEqual(json.loads(two_turns), json.loads(result.line))
        self.assertEqual(_length(two_turns), result.full_tokens)

    def test_max_length_truncation_decides_trainability(self):
        line = _row("answer")
        full = _length(line)

        result = analyze_row(STACK, line, **{**OPTIONS, "max_length": full - len("answer<｜end▁of▁sentence｜>")})

        self.assertEqual("kept", result.status)
        self.assertFalse(result.trainable)
        self.assertEqual(0, result.supervised)
        self.assertIsNone(result.line)

    def test_invalid_json_is_reported_not_raised(self):
        self.assertEqual("invalid", analyze_row(STACK, "{not json", **OPTIONS).status)


class StorageModelTest(unittest.TestCase):
    def test_file_bytes_match_torch_save(self):
        layout = FeatureLayout.build(aux_width=24, hidden_size=8, dtype=torch.bfloat16)
        for length in (1, 17, 300, 4097):
            record = {
                "input_ids": torch.zeros(length, dtype=torch.long),
                "loss_mask": torch.zeros(length, dtype=torch.long),
                "hidden_states": torch.zeros(1, length, 24, dtype=torch.bfloat16),
                "target_last_hidden_states": torch.zeros(1, length, 8, dtype=torch.bfloat16),
            }
            stream = io.BytesIO()
            torch.save(record, stream)
            estimate = layout.file_bytes(length)
            with self.subTest(length=length):
                self.assertGreaterEqual(estimate, stream.tell())
                self.assertLess(estimate - stream.tell(), 512)

    def test_sample_order_matches_datasets_shuffles(self):
        seed = 7
        first = Dataset.from_dict({"length": list(range(100, 140))})
        second = Dataset.from_dict({"length": list(range(500, 530))})
        keep = lambda row: row["length"] % 3 != 0
        built = [d.shuffle(seed=seed).filter(keep) for d in (first, second)]
        expected = concatenate_datasets(built).shuffle(seed=seed)["length"]

        results = [
            SimpleNamespace(
                tokens=np.asarray(d["length"], dtype=np.int64),
                trainable=np.asarray([keep({"length": v}) for v in d["length"]]),
            )
            for d in (first, second)
        ]
        actual = captured_sample_lengths(results, shuffle=True, seed=seed, num_samples=None)

        self.assertEqual(expected, actual.tolist())

    def test_batching_pads_to_the_longest_and_drops_the_partial_batch(self):
        layout = FeatureLayout(1, 1, torch.bfloat16, per_token_bytes=10, file_overhead_bytes=100)

        storage = feature_storage(
            np.asarray([3, 5, 2, 2, 9]), layout, batch_size=2, dp_size=1
        )

        self.assertEqual(4, storage["files"])
        self.assertEqual(1, storage["dropped_by_drop_last"])
        self.assertEqual(2 * 5 + 2 * 2, storage["tokens"])
        self.assertEqual(4 * 100 + 14 * 10, storage["bytes"])


class EndToEndTest(unittest.TestCase):
    def test_writes_length_limited_datasets_and_reports_the_mix(self):
        with tempfile.TemporaryDirectory() as directory:
            chat = os.path.join(directory, "chat.jsonl")
            trace = os.path.join(directory, "trace.jsonl")
            with open(chat, "w", encoding="utf-8") as stream:
                stream.write("\n".join([_row("a"), _row("b" * 200), "{bad"]) + "\n")
            with open(trace, "w", encoding="utf-8") as stream:
                stream.write(_row("first", "second", key="messages") + "\n")
            limit = _length(_row("a")) + 10
            args = parse_args(
                [
                    "--tokenizer-path", "unused",
                    "--data-path", chat,
                    "--last-turn-data-path", trace,
                    "--max-length", "100000",
                    "--max-tokens", str(limit),
                    "--output-dir", os.path.join(directory, "out"),
                    "--num-workers", "1",
                ]
            )

            report = run(args, stack=STACK)

            chat_source, trace_source = report["sources"]
            self.assertEqual((3, 1, 1, 1), tuple(chat_source[k] for k in ("rows", "invalid", "dropped_length", "samples")))
            self.assertEqual(1, trace_source["samples"])
            with open(os.path.join(directory, "out", "chat.jsonl"), encoding="utf-8") as stream:
                self.assertEqual([_row("a")], stream.read().splitlines())
            self.assertEqual(2, report["total"]["samples_captured"])
            layout = report["layout"]
            expected_bytes = sum(
                layout["bytes_per_file_overhead"] + s["tokens"]["total"] * layout["bytes_per_token"]
                for s in report["sources"]
            )
            self.assertEqual(expected_bytes, report["total"]["feature_bytes"])


if __name__ == "__main__":
    unittest.main()
