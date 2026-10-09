"""Qwen-style sparse MoE FFN for DFlash-family drafters.

The routing recipe is Qwen3-Next's, which Qwen3.8-Flash-Next (``qwen4_exp``)
keeps: softmax over all experts, top-k, the top-k weights renormalized, and one
shared expert scaled by a sigmoid gate. Expert width and naming follow the
target's MTP layer, so a drafter can be warm-started from it expert for expert.

Load balancing is the Switch Transformer auxiliary loss the target was trained
with (``E * sum_e f_e * P_e``, scaled by ``router_aux_loss_coef``), taken per
layer and averaged over layers -- Transformers pools the counts over layers
first, which only matters once layers disagree. It is chosen over DeepSeek-V4's
selection bias because the bias would have to be reproduced at serving time;
the loss leaves nothing behind in the checkpoint.

Expert parallelism uses the replicated-token layout of the DeepSeek-V4 drafter
(:mod:`.expert_parallel`): each rank owns ``num_experts / ep_size`` experts and
the routed outputs are summed over the EP group.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from .expert_parallel import _CopyToExpertParallel, _draft_ep_layout


def moe_enabled(config) -> bool:
    return int(getattr(config, "num_experts", 0) or 0) > 0


class QwenExpert(nn.Module):
    """One SwiGLU expert, named like the Qwen MoE checkpoints' per-expert keys."""

    def __init__(self, hidden_size: int, intermediate_size: int, act: str) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN[act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class QwenSparseMoE(nn.Module):
    """Softmax top-k routed experts plus a sigmoid-gated shared expert."""

    def __init__(self, config) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = int(config.num_experts)
        self.top_k = int(config.num_experts_per_tok)
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError(
                f"num_experts_per_tok={self.top_k} must be in "
                f"[1, num_experts={self.num_experts}]"
            )
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))
        self.aux_loss_coef = float(getattr(config, "router_aux_loss_coef", 0.0))
        act = getattr(config, "hidden_act", "silu")

        self.ep_group, self.ep_rank, self.ep_size = _draft_ep_layout()
        if self.num_experts % self.ep_size:
            raise ValueError(
                f"num_experts={self.num_experts} is not divisible by "
                f"expert_parallel_size={self.ep_size}"
            )
        local = self.num_experts // self.ep_size
        self.start_expert = self.ep_rank * local
        self.end_expert = self.start_expert + local

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        # Experts outside this rank's slice are None: their parameters exist
        # only on the owning rank, and the checkpoint keeps each expert's own
        # name so the expert-parallel shards union back into one state dict.
        self.experts = nn.ModuleList(
            [
                (
                    QwenExpert(self.hidden_size, config.moe_intermediate_size, act)
                    if self.start_expert <= expert < self.end_expert
                    else None
                )
                for expert in range(self.num_experts)
            ]
        )
        self.shared_expert = QwenExpert(
            self.hidden_size, config.shared_expert_intermediate_size, act
        )
        self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False)
        self._aux_losses: List[torch.Tensor] = []
        self._last_load: Optional[torch.Tensor] = None
        # Which of the next forward's flattened tokens count toward balance:
        # the training wrapper sets it so padded draft blocks, which the main
        # loss already excludes, neither pull on the router nor skew the load
        # telemetry. None counts every token.
        self.balance_mask: Optional[torch.Tensor] = None

        if self.ep_size > 1:
            # The router is replicated, but each rank sees gradient only
            # through its own experts; summing over EP recovers the full one.
            for parameter in self.gate.parameters():
                parameter.register_hook(self._reduce_over_ep)
            # Tells the optimizer which gradients are a disjoint slice, so the
            # global norm counts the replicated ones once rather than ep_size
            # times.
            for expert in range(self.start_expert, self.end_expert):
                self.experts[expert]._specforge_rank_local_parameters = True

    def _reduce_over_ep(self, gradient: torch.Tensor) -> torch.Tensor:
        reduced = gradient.clone()
        dist.all_reduce(reduced, group=self.ep_group)
        return reduced

    def route(self, x: torch.Tensor):
        """Return ``(weights, indices, probabilities)`` for ``x`` of shape [T, H]."""

        logits = self.gate(x)
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(x.dtype), indices, probabilities

    def _record_balance(self, indices: torch.Tensor, probabilities: torch.Tensor):
        tokens = probabilities.shape[0]
        if self.balance_mask is None:
            weight = probabilities.new_ones(tokens)
        else:
            weight = self.balance_mask.reshape(-1).to(
                device=probabilities.device, dtype=probabilities.dtype
            )
            if weight.numel() != tokens:
                raise ValueError(
                    f"MoE balance mask covers {weight.numel()} tokens but the "
                    f"forward routed {tokens}"
                )
        # Weights, not boolean indexing: indexing would add a host sync per
        # layer to learn the kept count.
        counts = probabilities.new_zeros(self.num_experts).scatter_add_(
            0, indices.reshape(-1), weight.repeat_interleave(self.top_k)
        )
        self._last_load = counts.detach()
        if not self.training or self.aux_loss_coef <= 0:
            return
        # Switch Transformer's balance term for this layer: the fraction of
        # top-k assignments each expert receives times its mean router
        # probability, summed and scaled by the expert count. Perfect balance
        # gives top_k. Both means run over the counted tokens only.
        counted = weight.sum().clamp_min(1.0)
        fraction = counts / counted
        mean_probability = (probabilities * weight[:, None]).sum(dim=0) / counted
        self._aux_losses.append(self.num_experts * (fraction * mean_probability).sum())

    def pop_aux_losses(self) -> List[torch.Tensor]:
        losses, self._aux_losses = self._aux_losses, []
        return losses

    def load_balance(self) -> Optional[tuple[float, float]]:
        """``(max/mean expert load, fraction of experts unused)`` of the last forward."""

        if self._last_load is None:
            return None
        load = self._last_load.float()
        return (
            float(load.max() / load.mean().clamp_min(1e-9)),
            float((load == 0).float().mean()),
        )

    def _group_by_expert(self, indices: torch.Tensor):
        """Sort assignments by expert with one host readback (see DeepSeek-V4's)."""

        flat = indices.reshape(-1)
        # Ascend has no AiCore ArgSort for integer keys; expert ids are exact
        # in float32, so the float view sorts to the same permutation.
        order = torch.argsort(flat.float(), stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts)
        return order, [0] + torch.cumsum(counts, dim=0).tolist()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, self.hidden_size)
        routed_input = (
            _CopyToExpertParallel.apply(flat, self.ep_group)
            if self.ep_size > 1
            else flat
        )
        weights, indices, probabilities = self.route(routed_input)
        self._record_balance(indices, probabilities)

        # Keep the router and every local expert in the graph even when this
        # rank's slice receives no token: DDP needs every parameter to join each
        # reduction, and the EP collectives must run in the same order on all
        # ranks. The zero terms change no value.
        routed = routed_input.float() * 0.0 + weights.float().sum() * 0.0
        order, bounds = self._group_by_expert(indices)
        for expert_id in range(self.start_expert, self.end_expert):
            start, end = bounds[expert_id], bounds[expert_id + 1]
            expert = self.experts[expert_id]
            if start == end:
                routed = routed + sum(
                    parameter.reshape(-1)[0].float() * 0.0
                    for parameter in expert.parameters()
                )
                continue
            slots = order[start:end]
            token = torch.div(slots, self.top_k, rounding_mode="floor")
            slot = slots % self.top_k
            contribution = expert(routed_input[token]) * weights[token, slot, None]
            routed = routed.index_add(0, token, contribution.float())

        if self.ep_size > 1:
            # Use the EP-summed value while autograd follows only the local
            # experts; _CopyToExpertParallel.backward sums the input gradients.
            full = routed.detach().clone()
            dist.all_reduce(full, group=self.ep_group)
            routed = routed + (full - routed).detach()

        shared = self.shared_expert(flat) * torch.sigmoid(self.shared_expert_gate(flat))
        return (routed.to(flat.dtype) + shared).view(shape)


__all__ = ["QwenExpert", "QwenSparseMoE", "moe_enabled"]
