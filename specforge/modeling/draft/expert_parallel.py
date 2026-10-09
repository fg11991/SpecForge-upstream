"""Expert-parallel helpers shared by the MoE drafters.

Expert parallelism here is the replicated-token layout: every rank of the EP
group runs the same tokens through a replicated router and its own slice of
the routed experts, and the routed outputs are summed across the group.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class _CopyToExpertParallel(torch.autograd.Function):
    """Identity in forward, sum local routed-input gradients in backward."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, group):
        ctx.group = group
        # Returning the input object directly lets autograd elide this boundary
        # in some versions. A clone makes the backward collective explicit.
        return value.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        gradient = grad_output.clone()
        dist.all_reduce(gradient, group=ctx.group)
        return gradient, None


def _draft_ep_layout():
    if not dist.is_available() or not dist.is_initialized():
        return None, 0, 1
    try:
        from specforge.distributed import get_draft_ep_group

        group = get_draft_ep_group()
    except (ImportError, AttributeError):
        group = None
    if group is None:
        return None, 0, 1
    return group, dist.get_rank(group), dist.get_world_size(group)
