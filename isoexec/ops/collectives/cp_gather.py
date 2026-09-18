"""The TRAINER-side context-parallel wires: gather a CP-local stream into the global packed order,
and run attention so that every row a CP rank keeps is the row a CP=1 trainer computes.

Context parallelism cuts every packed sequence into ``2*cp`` chunks and gives rank ``r`` chunks
``r`` and ``2cp-1-r`` (``cp_layout.py``). Everything per-token (norms, MLP, embed, head, logprobs)
runs on the local tokens unchanged. Attention does not: a token attends to its whole causal prefix,
most of which lives on other ranks.

**The layout this module installs (``gather_full_keep_owned``).** Each rank all-gathers q, k and v
over the CP group, puts them back in GLOBAL packed order, runs the UNCHANGED full-sequence attention
core on them -- the very call a CP=1 trainer makes on the same packed batch -- and keeps the rows
of its own tokens. The forward is therefore the CP=1 forward BY CONSTRUCTION: no kernel is asked to
be invariant under a new query/key geometry. It buys per-token activation memory, not attention
compute (every rank computes every row and discards ``(cp-1)/cp`` of them); the chunk-over-prefix
layout that would also save compute needs the kernel property ``tools/validation/probe_cp_attention.py``
measures, and is a second impl of this op if that probe passes.

**Backward.** Each rank's loss touches only its own rows, so its gradient w.r.t. the gathered
``Q_g/K_g/V_g`` is that rank's PARTIAL: exact zeros on other ranks' query rows, a partial sum on the
key/value rows its queries read. The gather's adjoint un-permutes and reduce-scatters with SUM over
the CP group. At ``cp == 2`` that SUM is ONE addition per element, which is commutative bit for bit,
so NCCL's reduction order cannot change the result; any other degree is refused here, where the
argument is made, rather than trusted to an admission table. Gradients are correct and repeatable;
they are NOT promised to equal a CP=1 run's bits (the partial sums associate differently).

Import-time rule (A20): ``torch.distributed`` is imported inside the functions that use it.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Callable

import torch

from ...schema import Placement
from .cp_layout import gathered_to_global, local_positions, local_to_global


class CpGatherError(ValueError):
    """The stream, the layout and the placement do not describe the same context-parallel cut."""


@dataclass(frozen=True)
class CpLayout:
    """One microbatch's zigzag layout as device tensors (built once, used by every attention row)."""

    cp: int
    rank: int
    total: int  #: global packed tokens (padded)
    local: int  #: this rank's tokens
    perm: torch.Tensor  #: ``global = gathered.index_select(0, perm)``
    inv_perm: torch.Tensor  #: ``gathered = global.index_select(0, inv_perm)``
    mine: torch.Tensor  #: global index of every local row, in local order
    positions: torch.Tensor  #: position of every local token inside its own sequence


def build_layout(cu_seqlens: "list[int]", cp: int, rank: int, device) -> CpLayout:
    perm = gathered_to_global(cu_seqlens, cp)
    inv = [0] * len(perm)
    for g, src in enumerate(perm):
        inv[src] = g
    mine = local_to_global(cu_seqlens, cp, rank)

    def t(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    return CpLayout(
        cp=cp, rank=rank, total=len(perm), local=len(mine), perm=t(perm), inv_perm=t(inv), mine=t(mine),
        positions=t(local_positions(cu_seqlens, cp, rank)),
    )


#: ``id(cu_seqlens tensor)`` -> (weak reference to that tensor, its layout). Keyed by the very OBJECT a
#: ``SequenceContext`` carries: a pipeline schedule keeps several microbatches in flight and recompute
#: re-enters a forward long after later microbatches started, so "the current layout" is not a
#: thing; the boundary tensor each attention call is handed identifies its microbatch. The entry dies
#: with the tensor, and the identity check below makes a recycled ``id`` a miss, never a stale hit.
#: (Not a ``WeakKeyDictionary``: its key comparison falls back to ``tensor == tensor``, which is
#: elementwise and has no truth value.)
_LAYOUTS: "dict[int, tuple[weakref.ref, CpLayout]]" = {}


def register_layout(cu_seqlens: torch.Tensor, layout: CpLayout) -> None:
    key = id(cu_seqlens)

    def _drop(_ref, key=key):
        _LAYOUTS.pop(key, None)

    _LAYOUTS[key] = (weakref.ref(cu_seqlens, _drop), layout)


def layout_for(cu_seqlens: torch.Tensor, cp: int, rank: int) -> CpLayout:
    """The registered layout of this boundary tensor, or a freshly built one (one host sync) when a
    caller did not register it (tests, a host that drives the seam itself)."""
    entry = _LAYOUTS.get(id(cu_seqlens))
    if entry is not None and entry[0]() is cu_seqlens and (entry[1].cp, entry[1].rank) == (cp, rank):
        return entry[1]
    layout = build_layout([int(v) for v in cu_seqlens.tolist()], cp, rank, cu_seqlens.device)
    register_layout(cu_seqlens, layout)
    return layout


def _cp_axis(placement: Placement):
    axis = placement.cp
    if axis.size != 2:
        raise CpGatherError(
            f"context-parallel gather at cp={axis.size}: the adjoint's SUM is order-free only for two "
            "contributors (one commutative add per element); other degrees need a fixed-order reduction"
        )
    if axis.group is None:
        raise CpGatherError("Placement.cp carries no process group; the host must hand in the live CP group")
    return axis


class _GatherGlobal(torch.autograd.Function):
    """``[T_local, ...]`` on every CP rank -> the GLOBAL packed ``[T, ...]`` (bytes), adjoint: un-permute
    and reduce-scatter SUM (one add per element at cp=2)."""

    @staticmethod
    def forward(ctx, x, group, layout: CpLayout):  # noqa: D102
        import torch.distributed as dist

        if x.shape[0] != layout.local:
            raise CpGatherError(f"stream has {x.shape[0]} rows but this rank's layout holds {layout.local}")
        x = x.contiguous()
        gathered = torch.empty((layout.cp * layout.local, *x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(gathered, x, group=group)
        ctx.group, ctx.layout = group, layout
        return gathered.index_select(0, layout.perm)

    @staticmethod
    def backward(ctx, grad):  # noqa: D102
        import torch.distributed as dist

        layout = ctx.layout
        ordered = grad.index_select(0, layout.inv_perm).contiguous()  # back to rank order, rank r's chunk at r
        out = torch.empty((layout.local, *grad.shape[1:]), dtype=grad.dtype, device=grad.device)
        dist.reduce_scatter_tensor(out, ordered, op=dist.ReduceOp.SUM, group=ctx.group)
        return out, None, None


class _KeepOwned(torch.autograd.Function):
    """The rows of this rank's own tokens out of a global stream; the adjoint writes them back into
    zeros with ``index_copy_`` (unique indices: deterministic, unlike ``index_add_``)."""

    @staticmethod
    def forward(ctx, x, mine):  # noqa: D102
        ctx.save_for_backward(mine)
        ctx.shape = tuple(x.shape)
        return x.index_select(0, mine)

    @staticmethod
    def backward(ctx, grad):  # noqa: D102
        (mine,) = ctx.saved_tensors
        out = torch.zeros(ctx.shape, dtype=grad.dtype, device=grad.device)
        out.index_copy_(0, mine, grad.contiguous())
        return out, None


def make_cp_gather(placement: Placement) -> Callable[[torch.Tensor, CpLayout], torch.Tensor]:
    """``gather(x_local, layout) -> x_global`` over ``placement.cp`` (forward runs with autograd off too)."""
    axis = _cp_axis(placement)

    def gather(x: torch.Tensor, layout: CpLayout) -> torch.Tensor:
        return _GatherGlobal.apply(x, axis.group, layout)

    return gather


def make_cp_attention_core(inner: Callable[..., torch.Tensor], placement: Placement) -> Callable[..., torch.Tensor]:
    """``core(q, k, v, cu_seqlens, max_q, scale)`` with the SAME signature as the core it wraps.

    ``q/k/v`` are CP-local (already roped at the GLOBAL positions the host put in the
    ``SequenceContext``); ``cu_seqlens`` and ``max_q`` describe the GLOBAL padded batch, which is
    exactly what the unchanged inner core is then called with."""
    axis = _cp_axis(placement)
    gather = make_cp_gather(placement)

    def core(q, k, v, cu_seqlens, max_q, scale):
        layout = layout_for(cu_seqlens, axis.size, axis.rank)
        out = inner(gather(q, layout), gather(k, layout), gather(v, layout), cu_seqlens, max_q, scale)
        if out.shape[0] != layout.total:
            raise CpGatherError(f"the inner attention core returned {out.shape[0]} rows for {layout.total} tokens")
        return _KeepOwned.apply(out, layout.mine)

    core.cp_layout = "gather_full_keep_owned"
    return core


__all__ = [
    "CpGatherError",
    "CpLayout",
    "build_layout",
    "layout_for",
    "make_cp_attention_core",
    "make_cp_gather",
    "register_layout",
]
