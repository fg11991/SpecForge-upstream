"""prepare_hidden_states tokenizes each source with its own loss-mask mode."""

import contextlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from datasets import Dataset

from scripts.prepare_hidden_states import (
    DATASET_MANIFEST_NAME,
    DataSource,
    _source_cache_key,
    build_dataset_manifest,
    build_processed_dataset,
    format_processed_sample,
    load_source_dataset,
    mix_source_datasets,
    parse_args,
    resolve_data_sources,
    print_processed_samples,
    summarize_source,
    supervised_spans,
    write_dataset_manifest,
)

BASE_ARGV = ["prepare_hidden_states.py", "--target-model-path", "target"]


def _args(*extra):
    with mock.patch("sys.argv", BASE_ARGV + list(extra)):
        return parse_args()


def _processed(tag, rows):
    """A processed source whose first token id names the source."""

    dataset = Dataset.from_dict(
        {
            "input_ids": [[[tag, index]] for index in range(rows)],
            "loss_mask": [[[0, 1]] for _ in range(rows)],
            "attention_mask": [[[1, 1]] for _ in range(rows)],
        }
    )
    dataset.set_format(type="torch")
    return dataset


def _tags(dataset):
    return [int(row["input_ids"][0, 0]) for row in dataset]


class DataSourceCliTest(unittest.TestCase):
    def test_each_flag_assigns_its_own_loss_mask_mode(self):
        args = _args(
            "--data-path",
            "cot.jsonl",
            "nocot.jsonl",
            "--last-turn-data-path",
            "trace.jsonl",
        )

        self.assertEqual(
            [
                DataSource("cot.jsonl", False),
                DataSource("nocot.jsonl", False),
                DataSource("trace.jsonl", True),
            ],
            resolve_data_sources(args),
        )

    def test_train_only_last_turn_applies_to_data_path_files(self):
        args = _args("--data-path", "cot.jsonl", "--train-only-last-turn")

        self.assertEqual([DataSource("cot.jsonl", True)], resolve_data_sources(args))

    def test_preformatted_paths_match_legacy_flags(self):
        for explicit, old in [
            ("--preformat-datapath", "--data-path"),
            ("--preformat-lastturndatapath", "--last-turn-data-path"),
        ]:
            for extra in [(), ("--train-only-last-turn",)]:
                new_args = _args(explicit, "text.jsonl", *extra)
                old_args = _args(old, "text.jsonl", "--is-preformatted", *extra)
                (new_source,) = resolve_data_sources(new_args)
                (old_source,) = resolve_data_sources(old_args)
                self.assertTrue(new_source.is_preformatted)
                self.assertEqual(old_source, new_source)
                self.assertEqual(
                    _source_cache_key(old_args, old_source),
                    _source_cache_key(new_args, new_source),
                )

    def test_reject_duplicate_across_formats(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            _args("--data-path", "a.jsonl", "--preformat-lastturndatapath", "./a.jsonl")

    def test_at_least_one_source_is_required(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            _args()

    def test_a_file_cannot_be_passed_twice(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            _args("--data-path", "a.jsonl", "--last-turn-data-path", "./a.jsonl")


class SourceBuildTest(unittest.TestCase):
    def test_capture_pipeline_applies_policy_to_raw_and_preformatted_sources(self):
        from tests.test_data.test_qwen38_template_serving import (
            MULTI_TURN,
            byte_tokenizer,
            render,
        )

        tokenizer = byte_tokenizer()
        original = render(MULTI_TURN, enable_thinking=True)
        with tempfile.TemporaryDirectory() as directory:
            for preformatted in (False, True):
                path = Path(directory) / f"source_{preformatted}.jsonl"
                record = (
                    {"text": original}
                    if preformatted
                    else {"conversations": MULTI_TURN}
                )
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                for flag, policy in (
                    ("--preserve-thinking", True),
                    ("--no-preserve-thinking", False),
                ):
                    args = _args(
                        "--preformat-data-path" if preformatted else "--data-path",
                        str(path),
                        flag,
                        "--chat-template",
                        "qwen3.8",
                        "--cache-dir",
                        directory,
                        "--build-dataset-num-proc",
                        "1",
                        "--max-length",
                        "32000",
                    )
                    (source,) = resolve_data_sources(args)
                    with mock.patch(
                        "scripts.prepare_hidden_states.rank_0_priority",
                        contextlib.nullcontext,
                    ):
                        dataset = build_processed_dataset(
                            args,
                            load_source_dataset(args, source),
                            tokenizer,
                            source=source,
                        )
                    self.assertEqual(len(dataset), 1)
                    self.assertEqual(
                        tokenizer.decode(dataset[0]["input_ids"].flatten()),
                        render(
                            MULTI_TURN,
                            enable_thinking=True,
                            preserve_thinking=policy,
                        ),
                    )

    def test_preserve_thinking_cli_forwarding_cache_and_manifest(self):
        source = DataSource("data.jsonl", False)
        keys = set()
        for flag, policy in (
            ([], None),
            (["--preserve-thinking"], True),
            (["--no-preserve-thinking"], False),
        ):
            args = _args("--data-path", source.path, *flag)
            self.assertIs(args.preserve_thinking, policy)
            keys.add(_source_cache_key(args, source))
            with (
                mock.patch(
                    "scripts.prepare_hidden_states.rank_0_priority",
                    contextlib.nullcontext,
                ),
                mock.patch(
                    "scripts.prepare_hidden_states.build_eagle3_dataset"
                ) as build_dataset,
            ):
                build_processed_dataset(
                    args,
                    mock.sentinel.dataset,
                    mock.sentinel.tokenizer,
                    source=source,
                )
            self.assertIs(build_dataset.call_args.kwargs["preserve_thinking"], policy)
            manifest = build_dataset_manifest(args, [], total_samples=0)
            if policy is None:
                self.assertNotIn("preserve_thinking", manifest)
            else:
                self.assertIs(manifest["preserve_thinking"], policy)
        self.assertEqual(len(keys), 3)

        default_args = _args("--data-path", source.path)
        manifest = build_dataset_manifest(default_args, [], total_samples=0)
        with tempfile.TemporaryDirectory() as directory:
            write_dataset_manifest(directory, manifest)
            default_args.preserve_thinking = False
            changed = build_dataset_manifest(default_args, [], total_samples=0)
            with self.assertRaisesRegex(ValueError, "preserve_thinking"):
                write_dataset_manifest(directory, changed)

    def test_build_forwards_the_mode_and_keys_the_cache_on_it(self):
        args = _args("--data-path", "data.jsonl")

        with (
            mock.patch(
                "scripts.prepare_hidden_states.rank_0_priority",
                new=contextlib.nullcontext,
            ),
            mock.patch(
                "scripts.prepare_hidden_states.build_eagle3_dataset"
            ) as build_dataset,
        ):
            for last_turn in (False, True):
                build_processed_dataset(
                    args,
                    mock.sentinel.dataset,
                    mock.sentinel.tokenizer,
                    source=DataSource("data.jsonl", last_turn),
                )

        every_turn, last_turn = build_dataset.call_args_list
        self.assertFalse(every_turn.kwargs["train_only_last_turn"])
        self.assertTrue(last_turn.kwargs["train_only_last_turn"])
        self.assertNotEqual(every_turn.kwargs["cache_key"], last_turn.kwargs["cache_key"])
        self.assertEqual(42, every_turn.kwargs["shuffle_seed"])

    def test_mixed_sources_load_and_supervise_the_expected_text(self):
        from tests.test_data.test_qwen38_template_serving import byte_tokenizer

        tokenizer = byte_tokenizer()
        messages = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "followup"},
            {"role": "assistant", "content": "final"},
        ]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        with tempfile.TemporaryDirectory() as directory:
            args_list = []
            for index, flag in enumerate(
                (
                    "--data-path",
                    "--last-turn-data-path",
                    "--preformat-data-path",
                    "--preformat-last-turn-data-path",
                )
            ):
                path = Path(directory) / f"{index}.jsonl"
                record = {"text": rendered} if index >= 2 else {"messages": messages}
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                args_list.extend([flag, str(path)])
            args = _args(
                *args_list,
                "--cache-dir",
                directory,
                "--chat-template",
                "qwen3.8",
                "--build-dataset-num-proc",
                "1",
            )
            sources = resolve_data_sources(args)
            datasets = []
            with mock.patch(
                "scripts.prepare_hidden_states.rank_0_priority", contextlib.nullcontext
            ):
                for source in sources:
                    raw = load_source_dataset(args, source)
                    datasets.append(
                        build_processed_dataset(args, raw, tokenizer, source=source)
                    )
            mixed = mix_source_datasets(datasets, shuffle=False, seed=42)
            self.assertEqual(4, len(mixed))
            for idx, row in enumerate(mixed):
                ids = row["input_ids"].flatten()
                mask = row["loss_mask"].flatten().bool()
                self.assertEqual(rendered, tokenizer.decode(ids))
                all_turns = "\n</think>\n\nfirst<|im_end|>\n"
                final = "\n</think>\n\nfinal<|im_end|>\n"
                self.assertEqual(
                    (all_turns if idx % 2 == 0 else "") + final,
                    tokenizer.decode(ids[mask]),
                )
            stats = [
                summarize_source(src, rows=1, dataset=data)
                for src, data in zip(sources, datasets)
            ]
            manifest = build_dataset_manifest(args, stats, total_samples=4)
            self.assertEqual(
                [False, False, True, True],
                [s["is_preformatted"] for s in manifest["sources"]],
            )
            self.assertIsNone(manifest["is_preformatted"])

    def test_cache_key_follows_file_edits_and_the_template(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data.jsonl")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write("{}\n")
            args = _args("--data-path", path, "--chat-template", "deepseek-v4")
            source = DataSource(path, False)
            original = _source_cache_key(args, source)

            with open(path, "a", encoding="utf-8") as stream:
                stream.write("{}\n")
            edited = _source_cache_key(args, source)
            args.chat_template = "llama3"
            other_template = _source_cache_key(args, source)

        self.assertEqual(3, len({original, edited, other_template}))


class MixSourcesTest(unittest.TestCase):
    def test_interleaves_sources_deterministically(self):
        sources = [_processed(1, 50), _processed(2, 50)]

        mixed = mix_source_datasets(sources, shuffle=True, seed=7)
        again = mix_source_datasets(sources, shuffle=True, seed=7)

        tags = _tags(mixed)
        self.assertEqual(tags, _tags(again))
        self.assertEqual([1] * 50 + [2] * 50, sorted(tags))
        self.assertNotEqual(sorted(tags), tags)
        self.assertIsInstance(mixed[0]["loss_mask"], torch.Tensor)

    def test_no_shuffle_keeps_command_line_order(self):
        mixed = mix_source_datasets(
            [_processed(1, 3), _processed(2, 2)], shuffle=False, seed=7
        )

        self.assertEqual([1, 1, 1, 2, 2], _tags(mixed))

    def test_a_single_source_keeps_its_own_order(self):
        source = _processed(1, 3)

        self.assertIs(source, mix_source_datasets([source], shuffle=True, seed=7))

    def test_summary_counts_supervised_tokens(self):
        stats = summarize_source(
            DataSource("trace.jsonl", True), rows=5, dataset=_processed(1, 3)
        )

        self.assertEqual(os.path.abspath("trace.jsonl"), stats["path"])
        self.assertTrue(stats["train_only_last_turn"])
        self.assertEqual(5, stats["rows"])
        self.assertEqual(3, stats["samples"])
        self.assertEqual(6, stats["tokens"])
        self.assertEqual(3, stats["supervised_tokens"])


class DatasetManifestTest(unittest.TestCase):
    @staticmethod
    def _manifest(**overrides):
        args = _args(
            "--data-path", "cot.jsonl", "--last-turn-data-path", "trace.jsonl"
        )
        for name, value in overrides.items():
            setattr(args, name, value)
        stats = [
            summarize_source(source, rows=2, dataset=_processed(index, 2))
            for index, source in enumerate(resolve_data_sources(args))
        ]
        return build_dataset_manifest(args, stats, total_samples=4)

    def test_uniform_formats_keep_the_legacy_manifest_shape(self):
        for preformatted in (False, True):
            manifest = self._manifest(is_preformatted=preformatted)
            self.assertIs(manifest["is_preformatted"], preformatted)
            for source in manifest["sources"]:
                self.assertNotIn("is_preformatted", source)

    def test_writes_once_then_accepts_the_same_dataset(self):
        manifest = self._manifest()
        with tempfile.TemporaryDirectory() as directory:
            path = write_dataset_manifest(directory, manifest)
            self.assertEqual(os.path.join(directory, DATASET_MANIFEST_NAME), path)
            self.assertEqual(path, write_dataset_manifest(directory, manifest))
            with open(path, encoding="utf-8") as stream:
                self.assertEqual(manifest, json.load(stream))

    def test_refuses_a_directory_built_from_another_mix(self):
        with tempfile.TemporaryDirectory() as directory:
            write_dataset_manifest(directory, self._manifest())

            with self.assertRaisesRegex(ValueError, "shuffle_seed"):
                write_dataset_manifest(directory, self._manifest(shuffle_seed=1))

    def test_refuses_existing_features_it_cannot_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            os.makedirs(os.path.join(directory, "rows_0-2000"))

            with self.assertRaisesRegex(ValueError, "cannot be verified"):
                write_dataset_manifest(directory, self._manifest())


class _CharTokenizer:
    @staticmethod
    def decode(token_ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in token_ids)


class PrintSamplesTest(unittest.TestCase):
    def test_flag_is_off_by_default(self):
        self.assertFalse(_args("--data-path", "a.jsonl").print_samples)
        self.assertTrue(_args("--data-path", "a.jsonl", "--print-samples").print_samples)

    def test_supervised_spans_are_half_open_runs_of_ones(self):
        self.assertEqual([(1, 3), (4, 5)], supervised_spans([0, 1, 1, 0, 1]))
        self.assertEqual([], supervised_spans([0, 0]))

    def test_marks_supervised_text_and_run_length_encodes_the_mask(self):
        text = "UQ<A>R</think>A!"
        mask = [0] * 5 + [1] * 11
        rendered = format_processed_sample(
            _CharTokenizer(),
            torch.tensor([[ord(c) for c in text]]),
            torch.tensor([mask]),
        )

        self.assertIn("UQ<A><<LOSS>>R</think>A!<</LOSS>>", rendered)
        self.assertIn("0x5 1x11", rendered)
        self.assertIn("tokens: 16, supervised tokens: 11", rendered)

    def test_prints_at_most_five_samples_per_source(self):
        with mock.patch("builtins.print") as printed:
            print_processed_samples(
                _CharTokenizer(), DataSource("trace.jsonl", True), _processed(65, 8)
            )

        headers = [
            call.args[0]
            for call in printed.call_args_list
            if call.args and "processed sample" in str(call.args[0])
        ]
        self.assertEqual(5, len(headers))
        self.assertIn("[last turn] trace.jsonl: processed sample 5/5", headers[-1])


if __name__ == "__main__":
    unittest.main()
