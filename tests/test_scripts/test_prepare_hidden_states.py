import contextlib
import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from scripts.prepare_hidden_states import (
    DataSource,
    HiddenStatesGenerator,
    _generate_shared_vocab_mapping,
    _prepare_shared_vocab_mapping,
    _resolve_draft_vocab_size,
    _reuse_shared_vocab_mapping,
    _validate_bounded_vocab_mapping,
    build_processed_dataset,
    build_target_model,
    parse_args,
    resolve_offline_capture_plan,
)
from specforge.algorithms.builtin import builtin_algorithm_registry

REPO_ROOT = Path(__file__).resolve().parents[2]


class PrepareHiddenStatesCaptureLayersTest(unittest.TestCase):
    def test_cli_defaults_to_legacy_eagle3_capture(self):
        argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
        ]
        with mock.patch("sys.argv", argv):
            args = parse_args()

        self.assertEqual("eagle3", args.strategy)
        self.assertIsNone(args.draft_model_config)
        self.assertIsNone(args.filter_candidate_samples)
        self.assertFalse(args.sglang_disable_radix_cache)
        self.assertFalse(hasattr(args, "draft_num_hidden_layers"))
        self.assertFalse(hasattr(args, "draft_block_size"))
        self.assertFalse(hasattr(args, "capture_layers"))

    def test_cli_can_explicitly_disable_radix_cache(self):
        argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
            "--sglang-disable-radix-cache",
        ]
        with mock.patch("sys.argv", argv):
            args = parse_args()

        self.assertTrue(args.sglang_disable_radix_cache)

    def test_cli_accepts_dflash_family_config(self):
        argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
            "--strategy",
            "dspark",
            "--draft-model-config",
            "configs/qwen3-4b-dspark.json",
        ]
        with mock.patch("sys.argv", argv):
            args = parse_args()

        self.assertEqual("dspark", args.strategy)
        self.assertEqual(
            "configs/qwen3-4b-dspark.json",
            args.draft_model_config,
        )
        self.assertFalse(hasattr(args, "capture_layers"))

    def test_cli_leaves_trainable_token_filtering_off_by_default(self):
        base_argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
        ]
        with mock.patch("sys.argv", base_argv):
            default_args = parse_args()
        with mock.patch("sys.argv", base_argv + ["--minimum-valid-tokens", "32"]):
            filtered_args = parse_args()

        self.assertIsNone(default_args.minimum_valid_tokens)
        self.assertEqual(32, filtered_args.minimum_valid_tokens)

    def test_dataset_build_forwards_the_trainable_token_threshold(self):
        argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
            "--minimum-valid-tokens",
            "32",
        ]
        with mock.patch("sys.argv", argv):
            args = parse_args()

        with (
            mock.patch(
                "scripts.prepare_hidden_states.rank_0_priority",
                new=contextlib.nullcontext,
            ),
            mock.patch(
                "scripts.prepare_hidden_states.build_eagle3_dataset"
            ) as build_dataset,
        ):
            build_processed_dataset(
                args,
                mock.sentinel.dataset,
                mock.sentinel.tokenizer,
                source=DataSource("data.jsonl", False),
            )

        self.assertEqual(32, build_dataset.call_args.kwargs["minimum_valid_tokens"])
        self.assertEqual(
            mock.sentinel.dataset, build_dataset.call_args.kwargs["dataset"]
        )

    def test_dataset_build_combines_threshold_and_algorithm_filter(self):
        argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
            "--minimum-valid-tokens",
            "32",
        ]
        with mock.patch("sys.argv", argv):
            args = parse_args()

        loss_mask_filter = mock.Mock(return_value=True)
        with (
            mock.patch(
                "scripts.prepare_hidden_states.rank_0_priority",
                new=contextlib.nullcontext,
            ),
            mock.patch(
                "scripts.prepare_hidden_states.build_eagle3_dataset"
            ) as build_dataset,
        ):
            build_processed_dataset(
                args,
                mock.sentinel.dataset,
                mock.sentinel.tokenizer,
                source=DataSource("data.jsonl", False),
                loss_mask_filter=loss_mask_filter,
            )

        self.assertEqual(32, build_dataset.call_args.kwargs["minimum_valid_tokens"])
        self.assertIs(
            loss_mask_filter,
            build_dataset.call_args.kwargs["loss_mask_filter"],
        )

    def test_dataset_build_bounds_smoke_candidates_before_tokenization(self):
        argv = [
            "prepare_hidden_states.py",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
            "--num-samples",
            "32",
            "--filter-candidate-samples",
            "256",
        ]
        with mock.patch("sys.argv", argv):
            args = parse_args()

        loss_mask_filter = mock.Mock(return_value=True)
        with (
            mock.patch(
                "scripts.prepare_hidden_states.rank_0_priority",
                new=contextlib.nullcontext,
            ),
            mock.patch(
                "scripts.prepare_hidden_states.build_eagle3_dataset"
            ) as build_dataset,
        ):
            build_processed_dataset(
                args,
                mock.sentinel.dataset,
                mock.sentinel.tokenizer,
                source=DataSource("data.jsonl", False),
                loss_mask_filter=loss_mask_filter,
            )

        self.assertEqual(256, build_dataset.call_args.kwargs["candidate_samples"])

    def test_bounded_smoke_is_rejected_for_pruned_vocab_mapping(self):
        with self.assertRaisesRegex(ValueError, "bounded smoke candidate set"):
            _validate_bounded_vocab_mapping(
                candidate_samples=256,
                draft_vocab_size=32_000,
                target_vocab_size=151_936,
            )

    def test_bounded_smoke_allows_full_vocab_without_mapping(self):
        _validate_bounded_vocab_mapping(
            candidate_samples=256,
            draft_vocab_size=151_936,
            target_vocab_size=151_936,
        )

    def test_bounded_smoke_allows_pruned_vocab_with_existing_mapping(self):
        _validate_bounded_vocab_mapping(
            candidate_samples=256,
            draft_vocab_size=32_000,
            target_vocab_size=151_936,
            vocab_mapping_path="mapping.pt",
        )

    def test_strategy_capture_plans_use_draft_owned_layers_and_schemas(self):
        expected = {
            "eagle3": (
                "qwen3-8b-eagle3.json",
                (1, 19, 36),
                {
                    "input_ids",
                    "loss_mask",
                    "aux_hidden_state",
                    "hidden_state",
                },
            ),
            "dflash": (
                "qwen3-8b-dflash.json",
                (1, 9, 17, 25, 33),
                {"input_ids", "loss_mask", "hidden_states"},
            ),
            "domino": (
                "qwen3-8b-domino.json",
                (1, 9, 17, 25, 33),
                {"input_ids", "loss_mask", "hidden_states"},
            ),
            "dspark": (
                "qwen3-4b-dspark.json",
                (1, 9, 17, 25, 33),
                {
                    "input_ids",
                    "loss_mask",
                    "hidden_states",
                    "target_last_hidden_states",
                },
            ),
        }
        target_config = SimpleNamespace(num_hidden_layers=40)

        for strategy, (config_name, layers, feature_names) in expected.items():
            args = SimpleNamespace(
                strategy=strategy,
                target_model_path="target",
                draft_model_config=str(REPO_ROOT / "configs" / config_name),
                trust_remote_code=False,
                cache_dir=None,
                output_path="offline-features",
                max_length=128,
            )
            with self.subTest(strategy=strategy):
                plan = resolve_offline_capture_plan(args, target_config)
                self.assertEqual(strategy, plan.strategy)
                expected_capture_method = {
                    "eagle3": "eagle3",
                    "dspark": "dspark",
                }.get(strategy, "dflash")
                self.assertEqual(expected_capture_method, plan.capture_method)
                self.assertEqual(layers, plan.capture_layers)
                self.assertEqual(feature_names, set(plan.layout.output_names))
                if strategy == "eagle3":
                    self.assertIsNone(plan.loss_mask_filter)
                else:
                    self.assertTrue(plan.loss_mask_filter([0, 1, 1]))
                    self.assertFalse(plan.loss_mask_filter([1, 0, 1]))

    def test_build_uses_dedicated_offline_loader(self):
        config = SimpleNamespace(num_hidden_layers=32, dtype=None)
        args = SimpleNamespace(
            target_model_path="target",
            trust_remote_code=True,
            sglang_attention_backend="fa3",
            sglang_mem_fraction_static=0.4,
            sglang_context_length=4096,
            sglang_enable_nccl_nvls=False,
            sglang_enable_symm_mem=False,
            sglang_enable_torch_compile=False,
            sglang_enable_dp_attention=False,
            sglang_enable_dp_lm_head=False,
            sglang_ep_size=1,
            sglang_disable_radix_cache=False,
            batch_size=4,
            max_length=128,
        )
        target = mock.Mock()
        with mock.patch(
            "scripts.prepare_hidden_states.load_offline_capture",
            return_value=target,
        ) as load:
            self.assertIs(
                build_target_model(args, config, capture_layers=[2, 7, 19]),
                target,
            )

        load.assert_called_once()
        self.assertEqual(load.call_args.args, ("target",))
        self.assertNotIn("device", load.call_args.kwargs)
        self.assertNotIn("cache_dir", load.call_args.kwargs)
        self.assertFalse(load.call_args.kwargs["disable_radix_cache"])
        target.set_capture_layers.assert_called_once_with(
            [2, 7, 19],
            capture_method="eagle3",
        )

    def test_build_accepts_pre_resolved_arbitrary_capture_layers(self):
        config = SimpleNamespace(num_hidden_layers=40, dtype=None)
        args = SimpleNamespace(
            target_model_path="target",
            trust_remote_code=True,
            sglang_attention_backend="fa3",
            sglang_mem_fraction_static=0.4,
            sglang_context_length=4096,
            sglang_enable_nccl_nvls=False,
            sglang_enable_symm_mem=False,
            sglang_enable_torch_compile=False,
            sglang_enable_dp_attention=False,
            sglang_enable_dp_lm_head=False,
            sglang_ep_size=1,
            sglang_disable_radix_cache=True,
            batch_size=4,
            max_length=128,
        )
        target = mock.Mock()
        capture_layers = [1, 9, 17, 25, 33]
        with mock.patch(
            "scripts.prepare_hidden_states.load_offline_capture",
            return_value=target,
        ) as load:
            self.assertIs(
                build_target_model(
                    args,
                    config,
                    capture_layers=capture_layers,
                    capture_method="dflash",
                ),
                target,
            )

        self.assertTrue(load.call_args.kwargs["disable_radix_cache"])
        target.set_capture_layers.assert_called_once_with(
            capture_layers,
            capture_method="dflash",
        )


class PrepareHiddenStatesSerializationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = builtin_algorithm_registry()

    @staticmethod
    def _generator(*, compress: bool) -> HiddenStatesGenerator:
        generator = HiddenStatesGenerator.__new__(HiddenStatesGenerator)
        generator.compress = compress
        generator.compression_level = 1
        return generator

    @staticmethod
    def _sources():
        return {
            "input_ids": torch.tensor([1, 2, 3]),
            "loss_mask": torch.tensor([1, 1, 0]),
            "aux_hidden_states": torch.arange(120, dtype=torch.float32).reshape(
                1, 3, 5 * 8
            ),
            "last_hidden_states": torch.arange(24, dtype=torch.float32).reshape(
                1, 3, 8
            ),
        }

    def test_saves_each_strategy_schema_compressed_and_uncompressed(self):
        cases = (
            ("eagle3", False),
            ("dflash", True),
            ("domino", False),
            ("dspark", True),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            for strategy, compress in cases:
                with self.subTest(strategy=strategy, compress=compress):
                    provider = self.registry.resolve(strategy).providers.offline_for(
                        "text"
                    )
                    record = provider.capture_layout.materialize(self._sources())
                    suffix = ".ckpt.gz" if compress else ".ckpt"
                    output_file = output_dir / f"{strategy}{suffix}"

                    generator = self._generator(compress=compress)
                    generator._save_tensor_sync(record, str(output_file))

                    if compress:
                        with gzip.open(output_file, "rb") as stream:
                            restored = torch.load(stream, weights_only=True)
                    else:
                        restored = torch.load(output_file, weights_only=True)
                    self.assertEqual(set(record), set(restored))
                    for feature_name, tensor in record.items():
                        self.assertTrue(
                            torch.equal(tensor, restored[feature_name]),
                            feature_name,
                        )

    def test_nan_in_any_strategy_mapped_tensor_skips_the_record(self):
        provider = self.registry.resolve("dflash").providers.offline_for("text")
        sources = self._sources()
        sources["aux_hidden_states"][0, 0, 0] = torch.nan
        record = provider.capture_layout.materialize(sources)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_file = Path(temporary_directory) / "nan.ckpt"
            generator = self._generator(compress=False)
            with mock.patch("builtins.print") as print_warning:
                generator._save_tensor_sync(record, str(output_file))

            self.assertFalse(output_file.exists())
            print_warning.assert_called_once()
            warning = str(print_warning.call_args.args[0])
            self.assertIn("hidden_states", warning)
            self.assertIn(str(output_file), warning)

    def test_interrupted_compressed_write_never_publishes_a_partial_file(self):
        generator = self._generator(compress=True)
        record = {"input_ids": torch.tensor([1, 2, 3])}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_file = Path(temporary_directory) / "sample.ckpt.gz"
            output_file.write_bytes(b"previous-complete-file")

            def interrupted_save(_record, stream):
                stream.write(b"partial")
                raise OSError("disk write interrupted")

            with (
                mock.patch(
                    "scripts.prepare_hidden_states.torch.save",
                    side_effect=interrupted_save,
                ),
                self.assertRaisesRegex(OSError, "disk write interrupted"),
            ):
                generator._save_tensor_sync(record, str(output_file))

            self.assertEqual(output_file.read_bytes(), b"previous-complete-file")
            self.assertEqual([], list(Path(temporary_directory).glob("*.tmp")))


class PrepareHiddenStatesVocabMappingTest(unittest.TestCase):
    def test_resolves_draft_vocab_size_from_local_json_file(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(
                json.dumps({"vocab_size": 16, "draft_vocab_size": 8}),
                encoding="utf-8",
            )

            self.assertEqual(_resolve_draft_vocab_size(str(config_path)), 8)

    def test_rejects_directory_and_hugging_face_repo_id(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "local JSON file"):
                _resolve_draft_vocab_size(directory)
        with self.assertRaisesRegex(FileNotFoundError, "local JSON file"):
            _resolve_draft_vocab_size("org/draft-model")

    def test_resolves_vocab_size_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "draft.json"
            config_path.write_text(json.dumps({"vocab_size": 16}), encoding="utf-8")

            self.assertEqual(_resolve_draft_vocab_size(str(config_path)), 16)

    def test_global_rank_zero_generates_fixed_mapping_path(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "vocab_mapping" / "vocab_mapping.pt"

            def generate(**kwargs):
                path = Path(kwargs["cache_dir"]) / f"{kwargs['cache_key']}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "d2t": torch.zeros(4, dtype=torch.long),
                        "t2d": torch.zeros(8, dtype=torch.bool),
                    },
                    path,
                )
                return str(path)

            with (
                mock.patch(
                    "scripts.prepare_hidden_states.generate_vocab_mapping_file",
                    side_effect=generate,
                ) as generate_mock,
                mock.patch(
                    "scripts.prepare_hidden_states.dist.get_rank", return_value=0
                ),
                mock.patch(
                    "scripts.prepare_hidden_states.dist.broadcast_object_list"
                ) as broadcast,
            ):
                actual = _generate_shared_vocab_mapping(
                    object(),
                    output_path=directory,
                    target_vocab_size=8,
                    draft_vocab_size=4,
                )

            self.assertEqual(actual, str(expected))
            self.assertTrue(expected.is_file())
            generate_mock.assert_called_once()
            broadcast.assert_called_once()

    def test_reuses_mapping_after_shape_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            source_dir = Path(directory) / "source"
            source_dir.mkdir()
            output_dir = Path(directory) / "features"
            mapping_path = source_dir / "mapping.pt"
            torch.save(
                {
                    "d2t": torch.zeros(4, dtype=torch.long),
                    "t2d": torch.zeros(8, dtype=torch.bool),
                },
                mapping_path,
            )
            with (
                mock.patch(
                    "scripts.prepare_hidden_states.dist.get_rank", return_value=0
                ),
                mock.patch("scripts.prepare_hidden_states.dist.broadcast_object_list"),
            ):
                actual = _reuse_shared_vocab_mapping(
                    str(mapping_path),
                    output_path=str(output_dir),
                    target_vocab_size=8,
                    draft_vocab_size=4,
                )

            published = output_dir / "vocab_mapping" / "vocab_mapping.pt"
            # A reused mapping must land where a generated one would, or a
            # later training run derives its own from these features.
            self.assertEqual(actual, str(published))
            self.assertTrue(published.is_file())
            self.assertEqual(published.read_bytes(), mapping_path.read_bytes())
            self.assertEqual(
                sorted(p.name for p in published.parent.iterdir()),
                ["vocab_mapping.pt"],
            )

    def test_reusing_the_already_published_mapping_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "features"
            published = output_dir / "vocab_mapping" / "vocab_mapping.pt"
            published.parent.mkdir(parents=True)
            torch.save(
                {
                    "d2t": torch.zeros(4, dtype=torch.long),
                    "t2d": torch.zeros(8, dtype=torch.bool),
                },
                published,
            )
            original = published.read_bytes()
            with (
                mock.patch(
                    "scripts.prepare_hidden_states.dist.get_rank", return_value=0
                ),
                mock.patch("scripts.prepare_hidden_states.dist.broadcast_object_list"),
            ):
                actual = _reuse_shared_vocab_mapping(
                    str(published),
                    output_path=str(output_dir),
                    target_vocab_size=8,
                    draft_vocab_size=4,
                )

            self.assertEqual(actual, str(published))
            self.assertEqual(published.read_bytes(), original)

    def test_rejects_existing_mapping_with_wrong_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            mapping_path = Path(directory) / "mapping.pt"
            torch.save(
                {
                    "d2t": torch.zeros(3, dtype=torch.long),
                    "t2d": torch.zeros(8, dtype=torch.bool),
                },
                mapping_path,
            )
            with (
                mock.patch(
                    "scripts.prepare_hidden_states.dist.get_rank", return_value=0
                ),
                mock.patch("scripts.prepare_hidden_states.dist.broadcast_object_list"),
                self.assertRaisesRegex(RuntimeError, "expected \\(4,\\)"),
            ):
                _reuse_shared_vocab_mapping(
                    str(mapping_path),
                    output_path=directory,
                    target_vocab_size=8,
                    draft_vocab_size=4,
                )

    @mock.patch("scripts.prepare_hidden_states._generate_shared_vocab_mapping")
    @mock.patch("scripts.prepare_hidden_states._reuse_shared_vocab_mapping")
    def test_existing_mapping_path_skips_generation(self, reuse, generate):
        reuse.return_value = "/resolved/mapping.pt"

        actual = _prepare_shared_vocab_mapping(
            object(),
            output_path="/unused/output",
            existing_mapping_path="/existing/mapping.pt",
            target_vocab_size=8,
            draft_vocab_size=4,
        )

        self.assertEqual(actual, "/resolved/mapping.pt")
        reuse.assert_called_once_with(
            "/existing/mapping.pt",
            output_path="/unused/output",
            target_vocab_size=8,
            draft_vocab_size=4,
        )
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
