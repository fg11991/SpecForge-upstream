"""The offline SGLang backend picks its implementation by sglang version.

sglang 0.5.14 (the Ascend stack) and 0.5.18 (upstream) differ in the APIs the
backend drives, so each has its own modules. These tests need no sglang: they
check the selection and read the sources for the calls each API requires.
"""

import ast
import os
import unittest
from pathlib import Path
from unittest import mock

from specforge.offline_capture import sglang_backend

BACKEND_DIR = Path(sglang_backend.__file__).parent
CURRENT = "specforge.offline_capture.sglang_backend"
V0514 = "specforge.offline_capture.sglang_backend.v0514"


def _calls(path: Path, attribute: str, owner: str = None):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
        and (
            owner is None
            or isinstance(node.func.value, ast.Name)
            and node.func.value.id == owner
        )
    ]


class BackendSelectionTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("SPECFORGE_SGLANG_BACKEND", None)

    def test_sglang_0514_uses_the_kept_backend(self):
        for version in ("0.5.14", "0.5.14.post2"):
            with self.subTest(version=version):
                self.assertEqual(sglang_backend.backend_package(version), V0514)

    def test_other_versions_use_the_current_backend(self):
        for version in ("0.5.18", "0.5.18.post1", "0.5.140", None):
            with self.subTest(version=version):
                with mock.patch.object(
                    sglang_backend, "_installed_sglang_version", return_value=None
                ):
                    self.assertEqual(sglang_backend.backend_package(version), CURRENT)

    def test_environment_overrides_the_version(self):
        os.environ["SPECFORGE_SGLANG_BACKEND"] = "v0514"
        self.assertEqual(sglang_backend.backend_package("0.5.18"), V0514)
        os.environ["SPECFORGE_SGLANG_BACKEND"] = "current"
        self.assertEqual(sglang_backend.backend_package("0.5.14"), CURRENT)
        os.environ["SPECFORGE_SGLANG_BACKEND"] = "0.5.14"
        with self.assertRaises(ValueError):
            sglang_backend.backend_package("0.5.14")


class BackendApiTest(unittest.TestCase):
    """Each implementation drives the API of its own sglang version."""

    def test_current_backend_uses_the_0518_request_and_batch_api(self):
        capture = BACKEND_DIR / "capture.py"
        self.assertTrue(_calls(capture, "set_extend_range"))
        keywords = {
            keyword.arg
            for call in _calls(capture, "init_new", "ForwardBatch")
            for keyword in call.keywords
        }
        self.assertIn("return_hidden_states_before_norm", keywords)

    def test_kept_backend_uses_the_0514_request_and_batch_api(self):
        capture = BACKEND_DIR / "v0514" / "capture.py"
        self.assertFalse(_calls(capture, "set_extend_range"))
        calls = _calls(capture, "init_new", "ForwardBatch")
        self.assertTrue(calls)
        for call in calls:
            # 0.5.14's init_new(batch, model_runner) reads per-forward options
            # from the batch and takes no keywords.
            self.assertEqual(call.keywords, [])

    def test_both_backends_keep_the_fork_capture_fixes(self):
        for path in (BACKEND_DIR / "capture.py", BACKEND_DIR / "v0514" / "capture.py"):
            with self.subTest(path=path.parent.name):
                source = path.read_text(encoding="utf-8")
                self.assertIn("_widen_max_total_tokens_for_hybrid_swa(server_args)", source)
                self.assertIn("server_args.disable_radix_cache", source)
                self.assertIn("set_dflash_layers_to_capture", source)

    def test_kept_backend_is_self_contained(self):
        for path in (BACKEND_DIR / "v0514").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level > 1:
                    self.fail(f"{path.name} imports outside v0514: {ast.dump(node)}")


if __name__ == "__main__":
    unittest.main()
