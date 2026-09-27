"""Row-parallel K reduction using a Placement's fixed contiguous leaves and balanced fp32 tree.
Each TP rank owns a subtree, preserving the expression across degrees dividing the leaf count."""

from __future__ import annotations

from collections.abc import Callable

import torch

from isoexec.schema import Placement, ShardError


def _tree_domain(placement: Placement, what: str) -> None:
    """Require a power-of-two leaf count with whole leaves owned by each TP rank.
    Placement validates dtype; table validation separately checks agreement with the recorded plan."""
    g, tp = int(placement.leaves), placement.tp.size
    if g < 1 or (g & (g - 1)) != 0:
        raise ShardError(f"{what}: leaves must be a power of two, got {g}")
    if tp > g or g % tp != 0:
        raise ShardError(f"{what}: tp={tp} must divide leaves={g} (every rank owns whole leaves of the fixed tree)")


def _reduction_plan(placement: Placement):
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import ReductionPlan  # type: ignore

    return ReductionPlan(
        num_leaves=int(placement.leaves),
        leaf_dtype=torch.bfloat16 if placement.leaf_dtype == "bf16" else torch.float32,
    )


def make_row_parallel(placement: Placement) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Compute local projection partials and combine them with the fixed TP tree."""
    _tree_domain(placement, "make_row_parallel")
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp > 1 and group is None:
        raise ShardError("Placement.tp.group is None at tp>1: shard() never creates groups (host-owned handles)")
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def _forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from pik.linear import row_parallel_linear  # type: ignore

        k_full = int(w.shape[1]) * tp
        with torch.no_grad():
            return row_parallel_linear(
                x, w, None, plan=_plan(), tp_size=tp, tp_rank=rank, k_full=k_full, group=group, out_dtype=x.dtype
            )

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return _forward(x, w)

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            dx = torch.ops.aten.mm.out(
                dy, w, out=torch.empty(dy.shape[0], w.shape[1], dtype=dy.dtype, device=dy.device)
            )
            dw = torch.ops.aten.mm.out(
                dy.t(), x, out=torch.empty(dy.shape[1], x.shape[1], dtype=dy.dtype, device=dy.device)
            )
            return dx, dw

    def row_parallel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.requires_grad or w.requires_grad:
            return _Fn.apply(x, w)
        return _forward(x, w)

    row_parallel.__name__ = row_parallel.__qualname__ = f"pik_row_parallel_tp{tp}"
    return row_parallel


def make_row_parallel_rs(placement: Placement) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Reduce projection partials with the fixed tree and retain this SP rank's token slice."""
    _tree_domain(placement, "make_row_parallel_rs")
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp < 2 or group is None:
        raise ShardError("make_row_parallel_rs needs tp >= 2 and a live TP group (host-owned handle)")
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def _forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from pik.linear import row_parallel_linear_rs  # type: ignore

        k_full = int(w.shape[1]) * tp
        with torch.no_grad():
            return row_parallel_linear_rs(
                x, w, plan=_plan(), tp_size=tp, tp_rank=rank, k_full=k_full, group=group, out_dtype=x.dtype
            )

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return _forward(x, w)

        @staticmethod
        def backward(ctx, dy):
            from isoexec.ops.collectives.tp_bytes import _gather_dim0

            x, w = ctx.saved_tensors
            dy = dy.contiguous()
            full = _gather_dim0(dy, tp, group)  # bytes: rank-ordered chunks of dY
            dx = torch.ops.aten.mm.out(
                full, w, out=torch.empty(full.shape[0], w.shape[1], dtype=full.dtype, device=full.device)
            )
            dw = torch.ops.aten.mm.out(
                full.t(), x, out=torch.empty(full.shape[1], x.shape[1], dtype=full.dtype, device=full.device)
            )
            return dx, dw

    def row_parallel_rs(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.requires_grad or w.requires_grad:
            return _Fn.apply(x, w)
        return _forward(x, w)

    row_parallel_rs.__name__ = row_parallel_rs.__qualname__ = f"pik_row_parallel_rs_tp{tp}"
    return row_parallel_rs


def make_row_parallel_partial(placement: Placement) -> Callable[..., torch.Tensor]:
    """Compute the local projection partial while deferring the cross-rank tree reduction."""
    _tree_domain(placement, "make_row_parallel_partial")
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp > 1 and group is None:
        raise ShardError("Placement.tp.group is None at tp>1: shard() never creates groups (host-owned handles)")
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def wire_dtype() -> torch.dtype:
        plan = _plan()
        # row_parallel_linear / ti_gemm: bf16 on the wire only when this rank's partial IS a leaf.
        return torch.bfloat16 if (plan.bf16_leaves and plan.leaves_per_rank(tp) == 1) else torch.float32

    def finish(part: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        from pik.allreduce import tree_all_reduce  # type: ignore

        plan = _plan()
        full = tree_all_reduce(part, group=group)
        if plan.bf16_leaves:
            full = full.to(torch.bfloat16)
        return full.to(out_dtype)

    def partial(x: torch.Tensor, w: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        from pik.gemm import ti_gemm  # type: ignore

        x = x.contiguous()
        lead, k_local = x.shape[:-1], x.shape[-1]
        k_full = int(w.shape[1]) * tp
        with torch.no_grad():
            part = ti_gemm(x.reshape(-1, k_local), w, plan=_plan(), tp_size=tp, tp_rank=rank, k_full=k_full, out=out)
        return part.reshape(*lead, -1)

    partial.__name__ = partial.__qualname__ = f"pik_row_parallel_partial_tp{tp}"
    partial.partial_only = True  # type: ignore[attr-defined]  -- what a shared-expert binding checks for
    partial.wire_dtype = wire_dtype  # type: ignore[attr-defined]
    partial.finish = finish  # type: ignore[attr-defined]
    partial.group = group  # type: ignore[attr-defined]
    return partial


def make_tree_all_reduce(placement: Placement) -> Callable[..., torch.Tensor]:
    """Build a fixed-tree all-reduce over the placement's TP group."""
    _tree_domain(placement, "make_tree_all_reduce")
    group = placement.tp.group
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def tree_all_reduce(partial: torch.Tensor, out=None, root_dtype=None) -> torch.Tensor:
        from pik.allreduce import tree_all_reduce as _ar  # type: ignore

        _plan()  # the same ReductionPlan row_parallel builds; kept resolved alongside the binding
        return _ar(partial, group=group, out=out, root_dtype=root_dtype)

    tree_all_reduce.__name__ = tree_all_reduce.__qualname__ = f"pik_tree_all_reduce_tp{placement.tp.size}"
    return tree_all_reduce


__all__ = [
    "make_row_parallel",
    "make_row_parallel_partial",
    "make_row_parallel_rs",
    "make_tree_all_reduce",
]
