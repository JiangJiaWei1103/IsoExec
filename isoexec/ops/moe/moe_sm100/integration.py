"""The `moe.expert_mlp` seam on sm100, in the shape `ops/moe/resolve.py` asks packages for."""

from __future__ import annotations

import torch

from isoexec.ops.moe.carriers import ExpertOutputs
from isoexec.ops.moe.moe_sm100 import ops
from isoexec.ops.moe.moe_sm100.spec import FC1_GLU_ACT

#: The registered impl id (`moe_sm100/spec.py`). The id IS the recipe.
IMPL = "sm100_tcgen05_v1"

#: The activation the fused FC1 epilogue implements, as the binding records it. SM90 spells its
#: own (`cuda_silu_mul_v1`); this is a different epilogue instantiation under a different id
#: because the accumulation history feeding it is tcgen05's, not wgmma's.
ACT = "sm100_cuda_silu_mul_v1"

_COUNTS = {"forward": 0}


def stats() -> dict:
    return dict(_COUNTS)


def expert_mlp(x, routing, gate_up, down, *, n_leaves: int = 8, compact_root: bool = False):
    """Dispatch, FC1 with the fused GLU epilogue, FC2 with the segment tree -> `ExpertOutputs`."""
    if compact_root:
        raise ValueError(
            "moe_sm100 does not offer compact (operand-dtype) FC2 roots; the multi-leaf root is "
            "an fp32 tree value and narrowing it would round the transport twice"
        )
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, routing.probs, gate_up, down) if isinstance(t, torch.Tensor)
    ):
        raise ValueError("moe_sm100 is forward-only; there is no sm100 grouped-GEMM backward")
    k = routing.indices.size(1)
    plan = ops.route(routing.indices.contiguous().to(torch.int32), gate_up.size(0))
    grouped_x, grouped_p = ops.dispatch(x, routing.probs.contiguous(), plan)
    rows = ops.experts(grouped_x, gate_up, down, plan.grouped, grouped_p, leaves=n_leaves)
    _COUNTS["forward"] += 1
    return ExpertOutputs(
        rows,
        "permuted",
        routing,
        # ``extra`` follows SM90's convention exactly: int64, one TOKEN index per grouped row --
        # not this package's ``inverse``, which is a flat (token, slot) route index. A consumer
        # that reads ``extra`` must get the same thing from either arch, and
        # ``moe_combine_backward.build_combine_rows`` is one such consumer.
        extra=plan.inverse.to(torch.int64).div(k, rounding_mode="floor"),
        combine_rows=plan.combine_rows,
    )


#: A consumer must opt in to anything; nothing here is inferred from a tensor's dtype.
expert_mlp.supports_compact_root = False

__all__ = ["ACT", "FC1_GLU_ACT", "IMPL", "expert_mlp", "stats"]
