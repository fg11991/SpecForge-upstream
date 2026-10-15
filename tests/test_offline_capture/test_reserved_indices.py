"""A new dataset fills the indices a kept feature set leaves free."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from scripts.prepare_hidden_states import (
    DATASET_MANIFEST_NAME,
    HiddenStatesGenerator,
    parse_args,
    write_reserved_dataset_manifest,
)
from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.offline_capture.reserved_indices import (
    IndexMap,
    ReservedIndexConflict,
    assign_free_indices,
    parse_index_ranges,
    plan_reserved_capture,
)

GROUP = 10


def _manifest(total, **overrides):
    manifest = {
        "version": 1,
        "target_model_path": "target",
        "chat_template": "qwen3.8",
        "renderer": None,
        "max_length": 2303,
        "is_preformatted": False,
        "sources": [{"path": "/data/new.jsonl"}],
        "total_samples": total,
    }
    manifest.update(overrides)
    return manifest


def _touch(root: Path, *indices, group=GROUP, suffix=".ckpt"):
    for index in indices:
        start = index // group * group
        directory = root / f"rows_{start}-{start + group}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"data_{index}{suffix}").write_bytes(b"x")


def _plan(root, reserved, total, existing=None, **base):
    return plan_reserved_capture(
        output_path=str(root),
        reserved=parse_index_ranges([reserved]),
        base_manifest=_manifest(total, **base),
        existing_manifest=existing,
        file_group_size=GROUP,
    )


class ParseRangesTest(unittest.TestCase):
    def test_accepts_every_separator_and_sorts_and_merges(self):
        self.assertEqual(
            parse_index_ranges(["300000～400000，0-200000", "150000~250000"]),
            [(0, 250000), (300000, 400000)],
        )
        self.assertEqual(parse_index_ranges(["0-10", "10-20"]), [(0, 20)])

    def test_rejects_empty_and_malformed_ranges(self):
        for spec in ("5-5", "9-3", "abc", "1-2-3", ""):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_index_ranges([spec])

    def test_cli_parses_the_flag_and_requires_a_vocab_decision(self):
        base = ["prepare_hidden_states.py", "--target-model-path", "t"]
        base += ["--data-path", "new.jsonl", "--reserved-index-ranges"]
        with mock.patch("sys.argv", base + ["0-20,30-40", "--skip-vocab-mapping"]):
            self.assertEqual(parse_args().reserved_index_ranges, [(0, 20), (30, 40)])
        with mock.patch("sys.argv", base + ["0-20"]), self.assertRaises(SystemExit):
            parse_args()


class AssignTest(unittest.TestCase):
    def test_fills_the_gaps_in_order_then_runs_past_the_last_range(self):
        reserved = [(0, 20), (30, 40)]
        self.assertEqual(assign_free_indices(reserved, 5), [(20, 25)])
        self.assertEqual(assign_free_indices(reserved, 10), [(20, 30)])
        self.assertEqual(assign_free_indices(reserved, 15), [(20, 30), (40, 45)])
        self.assertEqual(assign_free_indices([(5, 10)], 7), [(0, 5), (10, 12)])

    def test_index_map_follows_the_assignment(self):
        index_map = IndexMap([(20, 30), (40, 45)])
        self.assertEqual([index_map(p) for p in (0, 9, 10, 14)], [20, 29, 40, 44])
        self.assertEqual(index_map.spans(8, 12), [(28, 30), (40, 42)])
        with self.assertRaises(IndexError):
            index_map(15)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_kept_ranges_only_place_new_samples_in_the_gaps(self):
        _touch(self.root, *range(0, 20), *range(30, 38))
        old = _manifest(40, sources=[{"path": "/data/old.jsonl"}])
        plan = _plan(self.root, "0-20,30-40", 5, existing=old)
        self.assertEqual(plan.assigned, [(20, 25)])
        self.assertFalse(plan.resumed)
        self.assertEqual(plan.manifest["previous_manifest"], old)
        report = "\n".join(plan.report)
        self.assertIn("reserved 30-40: 8/10", report)
        self.assertIn("left empty", report)
        self.assertIn("25-30", report)
        self.assertIn("--reserved-index-ranges 0-25,30-40", report)

    def test_a_stale_file_in_a_gap_is_a_conflict_with_both_remedies(self):
        _touch(self.root, *range(0, 21), 27)
        with self.assertRaises(ReservedIndexConflict) as caught:
            _plan(self.root, "0-20", 5, existing=_manifest(30))
        message = str(caught.exception)
        self.assertIn("2 existing feature files", message)
        self.assertIn("20-21,27-28", message)
        self.assertIn("--reserved-index-ranges 0-21,27-28", message)
        self.assertIn("half-open", message)

    def test_resuming_the_same_job_accepts_its_own_files(self):
        _touch(self.root, *range(0, 20))
        first = _plan(self.root, "0-20", 15, existing=_manifest(20))
        (self.root / DATASET_MANIFEST_NAME).write_text(json.dumps(first.manifest))
        _touch(self.root, 20, 21, 22)
        again = _plan(self.root, "0-20", 15, existing=first.manifest)
        self.assertTrue(again.resumed)
        self.assertEqual(again.manifest, first.manifest)
        # Another dataset in the same slots is not a resume.
        with self.assertRaises(ReservedIndexConflict):
            _plan(
                self.root,
                "0-20",
                15,
                existing=first.manifest,
                sources=[{"path": "/data/other.jsonl"}],
            )

    def test_template_mismatch_is_refused_and_target_path_only_warned(self):
        _touch(self.root, *range(0, 5))
        with self.assertRaises(ReservedIndexConflict) as caught:
            _plan(self.root, "0-5", 3, existing=_manifest(5, chat_template="qwen3.5"))
        self.assertIn("chat_template", str(caught.exception))
        plan = _plan(self.root, "0-5", 3, existing=_manifest(5, target_model_path="x"))
        self.assertTrue(any("target_model_path" in line for line in plan.report))

    def test_files_from_another_group_size_and_duplicates_are_refused(self):
        _touch(self.root, 3, group=5)
        with self.assertRaises(ReservedIndexConflict) as caught:
            _plan(self.root, "0-5", 1)
        self.assertIn("--file-group-size", str(caught.exception))
        _touch(self.root, 3, suffix=".ckpt.gz")
        with self.assertRaises(ReservedIndexConflict) as caught:
            _plan(self.root, "0-5", 1)
        self.assertIn("more than one feature file", str(caught.exception))

    def test_a_kept_copy_in_a_nested_directory_is_refused(self):
        # The capture only checks <out>/rows_0-10/data_1.ckpt, so it would
        # write sample 1 again; training walks into backup/ and reads both.
        _touch(self.root, 0, 2)
        _touch(self.root / "backup", 1)
        with self.assertRaises(ReservedIndexConflict) as caught:
            _plan(self.root, "0-5", 1)
        self.assertIn("backup", str(caught.exception))
        self.assertIn("Move such files out", str(caught.exception))

    def test_every_empty_file_is_refused_not_only_reserved_ones(self):
        # Index 40 is past both the reserved range and the new samples
        # (5..6), so nothing would ever overwrite it.
        _touch(self.root, *range(0, 5))
        empty = self.root / "rows_40-50" / "data_40.ckpt"
        empty.parent.mkdir()
        empty.write_bytes(b"")
        with self.assertRaises(ReservedIndexConflict) as caught:
            _plan(self.root, "0-5", 2)
        self.assertIn("1 empty feature files", str(caught.exception))
        self.assertIn(str(empty), str(caught.exception))

    def test_without_a_manifest_it_warns_and_an_empty_range_is_flagged(self):
        _touch(self.root, *range(0, 5))
        plan = _plan(self.root, "0-5,50-60", 2)
        self.assertIsNone(plan.manifest["previous_manifest"])
        report = "\n".join(plan.report)
        self.assertIn("no dataset_manifest.json", report)
        self.assertIn("50-60 holds no feature files", report)

    def test_write_records_once_and_chains_the_previous_manifest(self):
        _touch(self.root, *range(0, 10))
        old = _manifest(20, sources=[{"path": "/data/old.jsonl"}])
        (self.root / DATASET_MANIFEST_NAME).write_text(json.dumps(old))
        _, assigned, _ = write_reserved_dataset_manifest(
            str(self.root), _manifest(4), [(0, 10)], GROUP
        )
        self.assertEqual(assigned, [(10, 14)])
        saved = json.loads((self.root / DATASET_MANIFEST_NAME).read_text())
        self.assertEqual(saved["previous_manifest"], old)
        self.assertEqual(saved["reserved_indices"]["reserved_ranges"], [[0, 10]])


class GenerateTest(unittest.TestCase):
    """The capture loop writes each new sample at its mapped index."""

    @staticmethod
    def _generator():
        generator = HiddenStatesGenerator.__new__(HiddenStatesGenerator)
        generator.model = SimpleNamespace(
            capture=lambda input_ids, **_: SimpleNamespace(
                hidden_states=[row.float().unsqueeze(-1) for row in input_ids],
                last_hidden_states=[row.float().unsqueeze(-1) for row in input_ids],
            )
        )
        generator.capture_layout = OfflineCaptureLayout(
            capture_method="eagle3",
            aux_feature="aux_hidden_state",
            last_hidden_feature="hidden_state",
            passthrough=(("input_ids", "input_ids"), ("loss_mask", "loss_mask")),
        )
        generator.show_progress = False
        generator.file_group_size = GROUP
        generator.compress = False
        generator.compression_level = 1
        generator.file_extension = ".ckpt"
        generator.num_io_threads = 2
        generator.pending_futures = []
        generator._save_tensor_async = generator._save_tensor_sync
        return generator

    @staticmethod
    def _batches(tags):
        return [
            {
                "input_ids": torch.tensor([[tag, tag]]),
                "attention_mask": torch.ones(1, 2, dtype=torch.long),
                "loss_mask": torch.ones(1, 2, dtype=torch.long),
            }
            for tag in tags
        ]

    def _run(self, out, tags, **kwargs):
        fake_dist = mock.Mock()
        fake_dist.get_process_group_ranks.return_value = [0]
        fake_dist.get_rank.return_value = 0
        module = "scripts.prepare_hidden_states"
        with (
            mock.patch(f"{module}.dist", fake_dist),
            mock.patch(f"{module}.get_tp_group"),
            mock.patch(f"{module}.get_dp_group"),
            mock.patch(f"{module}.is_tp_rank_0", return_value=True),
            mock.patch(f"{module}.get_local_device", return_value=torch.device("cpu")),
        ):
            self._generator().generate(self._batches(tags), str(out), **kwargs)

    @staticmethod
    def _written(out):
        return {
            int(path.stem.split("_")[1]): int(
                torch.load(path, weights_only=True)["input_ids"][0]
            )
            for path in Path(out).rglob("data_*.ckpt")
        }

    def test_new_samples_skip_the_reserved_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_map = IndexMap(assign_free_indices([(0, 8), (12, 30)], 6))
            self._run(
                tmp,
                [100, 101, 102, 103, 104, 105],
                start_idx=0,
                samples_per_dp=6,
                index_map=index_map,
            )
            self.assertEqual(
                self._written(tmp),
                {8: 100, 9: 101, 10: 102, 11: 103, 30: 104, 31: 105},
            )

    def test_sampler_padding_past_the_rank_share_is_not_written(self):
        # Rank 3 of 4 over 10 samples owns 2; DistributedSampler hands it a
        # third, repeated sample that would land on index 10.
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp, [3, 7, 1], start_idx=8, samples_per_dp=2)
            self.assertEqual(self._written(tmp), {8: 3, 9: 7})


if __name__ == "__main__":
    unittest.main()
