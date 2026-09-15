"""``training.dspark_finetune_scope``: train DeepSeek-V4 DSpark without its routed experts.

The routed experts are 19.3B of the drafter's 19.8B trainable parameters.
Freezing them must remove exactly those parameters from training, keep the
forward bit-identical, keep the input gradient the experts pass back to the
rest of the block, and keep the expert-parallel gradient norm exact.
"""

import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from pydantic import ValidationError
from torch.testing import assert_close

from specforge.algorithms.builtin import builtin_algorithm_registry
from specforge.algorithms.dspark import providers as dspark_providers
from specforge.config import Config
from specforge.modeling.draft.deepseek_v4_dspark import (
    DeepseekV4DSparkDraftModel,
    DeepseekV4MoE,
)
from specforge.optimizer import BF16Optimizer
from tests.test_config.test_schema import _payload
from tests.test_modeling.test_deepseek_v4_dspark import tiny_config


def _is_routed_expert(name):
    parts = name.split(".")
    return len(parts) > 3 and parts[2] == "ffn" and parts[3] == "experts"


def _trainable(model):
    return {name for name, p in model.named_parameters() if p.requires_grad}


def _forward_inputs(dtype=torch.float32):
    torch.manual_seed(3)
    return dict(
        position_ids=torch.arange(15).view(1, -1),
        attention_mask=torch.ones(1, 1, 5, 15, dtype=torch.bool),
        noise_embedding=torch.randn(1, 5, 16, dtype=dtype),
        target_hidden=torch.randn(1, 10, 48, dtype=dtype, requires_grad=True),
    )


class FinetuneScopeModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = DeepseekV4DSparkDraftModel(tiny_config())
        self.initial = _trainable(self.model)

    def test_freeze_routed_experts_freezes_exactly_the_routed_experts(self):
        self.model.apply_finetune_scope("freeze_routed_experts")

        frozen = self.initial - _trainable(self.model)
        self.assertTrue(frozen)
        self.assertEqual(frozen, {n for n in self.initial if _is_routed_expert(n)})
        remaining = _trainable(self.model)
        self.assertTrue(any(".ffn.shared_experts." in n for n in remaining))
        self.assertTrue(any(n.endswith(".ffn.gate.weight") for n in remaining))
        self.assertTrue(any(".attn." in n for n in remaining))
        self.assertIn("mtp.0.main_proj.weight", remaining)

    def test_scopes_never_unfreeze_the_draft_embedding_and_head(self):
        for scope in ("all", "freeze_routed_experts", "freeze_routed_experts_and_router"):
            with self.subTest(scope=scope):
                self.model.apply_finetune_scope(scope)
                self.assertFalse(self.model.mtp[0].embed.weight.requires_grad)
                self.assertFalse(self.model.mtp[-1].head.weight.requires_grad)

    def test_all_changes_nothing_and_repeating_a_scope_is_idempotent(self):
        self.model.apply_finetune_scope("all")
        self.assertEqual(_trainable(self.model), self.initial)
        self.model.apply_finetune_scope("freeze_routed_experts")
        once = _trainable(self.model)
        self.model.apply_finetune_scope("freeze_routed_experts")
        self.assertEqual(_trainable(self.model), once)

    def test_router_scope_freezes_the_gate_and_its_bias_correction(self):
        self.model.apply_finetune_scope("freeze_routed_experts_and_router")

        frozen = self.initial - _trainable(self.model)
        self.assertEqual(
            frozen,
            {
                n
                for n in self.initial
                if _is_routed_expert(n) or n.endswith(".ffn.gate.weight")
            },
        )
        gate = self.model.mtp[0].ffn.gate
        gate(torch.zeros(4, gate.weight.shape[1]))
        before = gate.bias.clone()
        gate.after_optimizer_step()
        self.assertTrue(torch.equal(gate.bias, before))

    def test_freeze_routed_experts_keeps_the_bias_correction(self):
        self.model.apply_finetune_scope("freeze_routed_experts")
        gate = self.model.mtp[0].ffn.gate
        gate(torch.zeros(4, gate.weight.shape[1]))
        before = gate.bias.clone()
        gate.after_optimizer_step()
        self.assertFalse(torch.equal(gate.bias, before))

    def test_unknown_scope_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown DSpark finetune scope"):
            self.model.apply_finetune_scope("experts_only")

    def test_forward_and_input_gradient_are_unchanged_by_freezing(self):
        def run(model):
            inputs = _forward_inputs()
            output = model(**inputs)
            output.float().square().sum().backward()
            return output.detach(), inputs["target_hidden"].grad

        torch.manual_seed(11)
        reference = DeepseekV4DSparkDraftModel(tiny_config())
        reference.load_state_dict(self.model.state_dict())
        expected_output, expected_input_grad = run(reference)

        self.model.apply_finetune_scope("freeze_routed_experts")
        output, input_grad = run(self.model)

        assert_close(output, expected_output, rtol=0, atol=0)
        # The experts' dL/dx still reaches the target hidden states.
        assert_close(input_grad, expected_input_grad, rtol=0, atol=0)
        for name, parameter in self.model.named_parameters():
            if _is_routed_expert(name):
                self.assertIsNone(parameter.grad, name)
        reference_grads = dict(reference.named_parameters())
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad and reference_grads[name].grad is not None:
                assert_close(parameter.grad, reference_grads[name].grad, rtol=0, atol=0)

    def test_optimizer_holds_no_routed_expert_state(self):
        self.model.apply_finetune_scope("freeze_routed_experts")
        optimizer = BF16Optimizer(self.model, lr=1e-3)

        names = {id(p): n for n, p in self.model.named_parameters()}
        held = [names[id(p)] for p in optimizer.model_params]
        self.assertFalse(any(_is_routed_expert(n) for n in held))
        self.assertEqual(
            sum(p.numel() for p in optimizer.fp32_params),
            sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        )


class _MarkedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.replicated = nn.Linear(4, 4, bias=False)
        self.local_expert = nn.Linear(4, 4, bias=False)
        self.local_expert._specforge_rank_local_parameters = True


class FrozenExpertGradNormTest(unittest.TestCase):
    def test_frozen_rank_local_experts_still_keep_the_replicated_norm_exact(self):
        """With no trainable rank-local parameter left, replicas still count once.

        If the frozen experts lost their marker, the optimizer would see no
        rank-local parameter at all and sum the replicated squares over the
        group: sqrt(ep_size) too large.
        """
        group_size = 4
        torch.manual_seed(7)
        model = _MarkedModel()
        model.local_expert.requires_grad_(False)
        optimizer = BF16Optimizer(model, lr=1e-3, max_grad_norm=1e9)
        model.replicated.weight.grad = torch.randn_like(model.replicated.weight)
        replicated_sq = model.replicated.weight.grad.square().sum().item()
        optimizer.configure_grad_norm_reduction(
            process_group=None, enabled=True, partition_replicated=True
        )

        fake = mock.MagicMock()
        fake.is_available.return_value = True
        fake.is_initialized.return_value = True
        fake.get_world_size.return_value = group_size
        fake.all_reduce.side_effect = lambda tensor, op=None, group=None: tensor.mul_(
            group_size
        )
        fake.ReduceOp.SUM = "sum"
        with mock.patch("specforge.optimizer.dist", fake):
            total_norm, _ = optimizer._grad_norm_and_clip_coefficient()

        self.assertAlmostEqual(float(total_norm), math.sqrt(replicated_sq), places=4)


def _frozen_expert_parallel_worker(rank, init_file):
    if os.uname().sysname == "Darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.manual_seed(29)
    config = tiny_config()
    reference = DeepseekV4MoE(config)
    initial_state = reference.state_dict()
    reference_input = torch.randn(2, 3, config.hidden_size, requires_grad=True)
    for expert in reference.experts:
        expert.requires_grad_(False)

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    with torch.no_grad():
        dist.broadcast(reference_input, src=0)
    reference_output = reference(reference_input)
    import specforge.distributed as distributed

    distributed._DRAFT_EP_GROUP = dist.group.WORLD
    try:
        sharded = DeepseekV4MoE(config)
        sharded.load_state_dict(initial_state, strict=False)
        for expert in sharded.experts:
            if expert is not None:
                expert.requires_grad_(False)
        sharded_input = reference_input.detach().clone().requires_grad_(True)
        sharded_output = sharded(sharded_input)
        output_gradient = torch.randn_like(reference_output)
        dist.broadcast(output_gradient, src=0)
        reference_output.backward(output_gradient)
        sharded_output.backward(output_gradient)

        assert_close(sharded_output, reference_output, rtol=1e-5, atol=1e-6)
        assert_close(sharded_input.grad, reference_input.grad, rtol=1e-5, atol=1e-6)
        assert_close(
            sharded.gate.weight.grad, reference.gate.weight.grad, rtol=1e-5, atol=1e-6
        )
        assert_close(
            sharded.shared_experts.w1.weight.grad,
            reference.shared_experts.w1.weight.grad,
            rtol=1e-5,
            atol=1e-6,
        )
        for expert_id in range(sharded.start_expert, sharded.end_expert):
            for parameter in sharded.experts[expert_id].parameters():
                assert parameter.grad is None
    finally:
        distributed._DRAFT_EP_GROUP = None
        dist.destroy_process_group()


class FrozenExpertParallelTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_available(), "torch.distributed is unavailable")
    def test_two_rank_expert_parallel_with_frozen_experts_matches_unsharded(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _frozen_expert_parallel_worker,
                args=(os.path.join(directory, "gloo-init"),),
                nprocs=2,
                join=True,
            )


class FinetuneScopeWiringTest(unittest.TestCase):
    def test_schema_accepts_the_scopes_for_dspark_only(self):
        payload = _payload("dspark")
        payload["training"] = {
            "strategy": "dspark",
            "dspark_finetune_scope": "freeze_routed_experts",
        }
        config = Config.model_validate(payload)
        self.assertEqual(config.training.dspark_finetune_scope, "freeze_routed_experts")
        self.assertEqual(
            Config.model_validate(_payload("dspark")).training.dspark_finetune_scope,
            "all",
        )

        other = _payload("dflash")
        other["training"] = {
            "strategy": "dflash",
            "dspark_finetune_scope": "freeze_routed_experts",
        }
        with self.assertRaisesRegex(ValidationError, "only to training.strategy=dspark"):
            Config.model_validate(other)

        typo = _payload("dspark")
        typo["training"] = {"strategy": "dspark", "dspark_finetune_scope": "experts"}
        with self.assertRaises(ValidationError):
            Config.model_validate(typo)

    def test_build_draft_applies_the_scope_after_the_warm_start(self):
        model = DeepseekV4DSparkDraftModel(tiny_config())
        config = SimpleNamespace(
            training=SimpleNamespace(dspark_finetune_scope="freeze_routed_experts")
        )
        with mock.patch(
            "specforge.algorithms.model_providers.build_registered_draft",
            return_value=model,
        ):
            built = dspark_providers.build_draft(config, None)
        self.assertIs(built, model)
        self.assertFalse(model.mtp[0].ffn.experts[0].w1.weight.requires_grad)

    def test_build_draft_refuses_a_scope_on_a_drafter_without_routed_experts(self):
        config = SimpleNamespace(
            training=SimpleNamespace(dspark_finetune_scope="freeze_routed_experts")
        )
        with mock.patch(
            "specforge.algorithms.model_providers.build_registered_draft",
            return_value=nn.Linear(2, 2),
        ):
            with self.assertRaisesRegex(ValueError, "DeepseekV4DSparkDraftModel"):
                dspark_providers.build_draft(config, None)

    def test_resume_contract_records_the_scope_only_when_something_is_frozen(self):
        step = builtin_algorithm_registry().resolve("dspark").providers.step
        draft = SimpleNamespace(
            config=SimpleNamespace(dspark_num_layers=3, num_hidden_layers=3),
            target_layer_ids=[1, 2, 3],
        )
        training_model = SimpleNamespace(
            block_size=5,
            mask_token_id=1,
            attention_backend="eager",
            num_anchors=8,
            loss_decay_gamma=None,
            dspark_ce_loss_alpha=0.1,
            dspark_l1_loss_alpha=0.9,
            dspark_confidence_head_alpha=1.0,
        )

        def contract(scope):
            config = SimpleNamespace(training=SimpleNamespace(dspark_finetune_scope=scope))
            return step.resume_contract(config, draft, training_model)

        self.assertNotIn("dspark_finetune_scope", contract("all"))
        self.assertNotIn(
            "dspark_finetune_scope", step.resume_contract(None, draft, training_model)
        )
        self.assertEqual(
            contract("freeze_routed_experts")["dspark_finetune_scope"],
            "freeze_routed_experts",
        )


if __name__ == "__main__":
    unittest.main()
