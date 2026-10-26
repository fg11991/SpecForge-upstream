"""When DSpark's L1/acceptance terms use the fused TV kernel.

The fused kernel compares two softmaxes over the head it is given, so under a
pruned vocabulary it would report the renormalized acceptance instead of the
true ``sum_i min(q_i, p_i)``; it is also unvalidated on Ascend. These tests pin
the policy without needing Triton or an accelerator.
"""

import os
import types
import unittest
from unittest import mock

import torch

from specforge.algorithms.common import dflash_family_model as family
from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel


def _policy(use_draft_vocab, logits, env=None, available=True):
    model = types.SimpleNamespace(use_draft_vocab=use_draft_vocab)
    environ = {} if env is None else {"SPECFORGE_DSPARK_FUSED_LOSS": env}
    with (
        mock.patch.dict(os.environ, environ, clear=False),
        mock.patch.object(
            family, "_fused_dspark_loss_available", return_value=available
        ),
    ):
        if env is None:
            os.environ.pop("SPECFORGE_DSPARK_FUSED_LOSS", None)
        return OnlineDSparkModel._use_fused_dspark_loss(model, logits)


class _FakeLogits:
    """Stands in for a bf16 accelerator tensor: only dtype and device are read."""

    def __init__(self, device_type, dtype=torch.bfloat16):
        self.dtype = dtype
        self.device = types.SimpleNamespace(type=device_type)


class DSparkFusedLossPolicyTest(unittest.TestCase):
    def test_pruned_vocabulary_never_uses_the_fused_kernel(self):
        for env in (None, "1"):
            with self.subTest(env=env):
                self.assertFalse(_policy(True, _FakeLogits("cuda"), env=env))

    def test_default_runs_fused_only_for_bf16_on_cuda(self):
        self.assertTrue(_policy(False, _FakeLogits("cuda")))
        self.assertFalse(_policy(False, _FakeLogits("cuda", torch.float32)))
        self.assertFalse(_policy(False, _FakeLogits("npu")))
        self.assertFalse(_policy(False, _FakeLogits("cpu")))
        self.assertFalse(_policy(False, _FakeLogits("cuda"), available=False))

    def test_explicit_zero_disables_it(self):
        self.assertFalse(_policy(False, _FakeLogits("cuda"), env="0"))

    def test_explicit_one_forces_the_kernel(self):
        # The kernel itself refuses to run without Triton.
        self.assertTrue(_policy(False, _FakeLogits("npu"), env="1"))
        self.assertTrue(_policy(False, _FakeLogits("cpu"), env="1", available=False))

    def test_availability_needs_an_accelerator_tensor(self):
        self.assertFalse(family._fused_dspark_loss_available(torch.zeros(1)))


if __name__ == "__main__":
    unittest.main()
