"""The two TRAINER-side TP collectives ``shard()`` installs: ``tp_copy`` and ``all_gather``.

Both exist for the same reason, and it is a gradient reason. A column-parallel projection
``y_local = mm(x, W_local)`` is correct in the forward -- every rank holds the whole ``x`` and its
own columns of ``W`` -- and WRONG in the backward: ``dx_local = dy_local @ W_local`` is this rank's
PARTIAL derivative with respect to ``x``, one term of a sum over the ``tp`` column blocks, and until
M4 nothing summed those terms. The trainer therefore stepped on ``1/tp`` of every activation
gradient that fed a column-parallel site (R0). ``tp_copy`` is the missing half of that pair: the
identity in the forward, the SUM over the TP group in the backward -- Megatron's
``copy_to_tensor_model_parallel_region`` ``f``, stated as an op the composition can attest.

``all_gather`` is the movement decision 1 needs. On a trainer, a projection with fewer declared
units than TP ranks (kv heads below TP) is SPLIT finer than a unit rather than replicated, so a rank
holds a fraction of a kv head and must gather the whole head's activation back from the peers that
share it. Its adjoint is the matching reduce-scatter.

**Why neither uses an NCCL reduction.** IsoExec does not impose a process-wide
``NCCL_MAX_NCHANNELS=1`` / ``NCCL_ALGO=allreduce:tree`` pin on the trainer, so an NCCL SUM's
per-element addition order becomes a function of the channel count and the payload size. Both
backward reductions here are therefore pik's FIXED tree (``ops/collectives/pik/allreduce.py``): bf16
leaves, fp32 adds down a balanced binary tree over rank order, one root round. Identical bits on
every rank, identical bits at every channel count, identical bits run to run. NCCL moves bytes.

**Forward cost.** ``tp_copy`` forward is ``x.view_as(x)`` -- metadata, no kernel, no copy.
``all_gather`` forward is one ``all_gather_into_tensor`` plus one permute/reshape copy, and nothing
else. At TP=1 neither is installed at all: the module attribute stays ``common.bindings.identity``
and the aten graph is the TP=1 graph it has always been.

Import-time rule (A20): pik and ``torch.distributed`` are imported inside the functions that use
them, never at module scope.
"""

from __future__ import annotations

import functools
from typing import Callable

import torch

from ...schema import Placement


class TpBytesError(ValueError):
    """A geometry or placement these collectives refuse."""


def _tp(placement: Placement) -> tuple[int, int, object]:
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp > 1 and group is None:
        raise TpBytesError(
            "Placement.tp.group is None at tp>1: these collectives never create groups (host-owned handles)"
        )
    return tp, rank, group


class _TpCopy(torch.autograd.Function):
    """Identity forward, fixed-tree SUM backward over the TP group.

    The forward is ``x.view_as(x)``: a new tensor object over the same storage, so the graph gets a
    node to hang the backward on at the cost of a metadata operation and no kernel launch. Returning
    ``x`` itself would make the output the same object as the input, which autograd treats as a
    marked-dirty in-place result -- a different (and wrong) meaning.

    The backward SUMs this rank's partial ``dx`` with every peer's. It is pik's fixed tree, not
    ``dist.all_reduce``: see the module docstring. ``g`` arrives bf16 on every wrapped site (the
    residual stream carries bf16), which is a legal leaf wire -- the tree still adds in fp32 and
    rounds once at the root.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):  # type: ignore[override]
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        from .pik.allreduce import tree_all_reduce

        return tree_all_reduce(g.contiguous(), group=ctx.group), None


def make_tp_copy(placement: Placement) -> Callable[[torch.Tensor], torch.Tensor]:
    """``collectives.tp_copy`` at TP>1: identity forward, fixed-tree SUM backward.

    One call per module INPUT, not per GEMM: the four attention projections read the same ``xc``, so
    autograd accumulates their four partial ``dx`` into ``xc``'s grad before this one tree runs. That
    is the same total as one SUM per projection and it costs one collective instead of four.
    """
    tp, _rank, group = _tp(placement)

    def tp_copy(x: torch.Tensor) -> torch.Tensor:
        if not x.requires_grad or not torch.is_grad_enabled():
            return x
        return _TpCopy.apply(x, group)

    tp_copy.__name__ = tp_copy.__qualname__ = f"tp_copy_tp{tp}"
    return tp_copy


class _AllGather(torch.autograd.Function):
    """Concatenate this rank's ``[T, n]`` block with its peers' along the last dim, in RANK ORDER.

    ``select=(lo, hi)`` keeps only a contiguous range of rank slots, which is what a kv gather wants:
    the ``tp // kv_heads`` ranks that share one kv head, and nobody else.

    Forward: one ``all_gather_into_tensor`` into ``[tp, T, n]`` (NCCL moves bytes; there is no
    arithmetic to order), then ONE permute+reshape copy to ``[T, (hi-lo)*n]``. Column ``j`` of the
    result is column ``lo*n + j`` of the full logical projection, so ``kv_gather(mm(x, W_local))``
    equals the corresponding column slice of ``mm(x, W_full)`` bitwise -- the batch-invariant GEMM's
    K-reduction does not depend on N.

    Backward: the adjoint of a rank-ordered concat is a reduce-scatter of the scattered gradient.
    This rank's ``g`` is placed into slots ``[lo, hi)`` of a zeroed ``[tp, T, n]`` buffer and
    ``tree_reduce_scatter`` returns rank ``r``'s equal first-dim chunk of the tree root -- i.e. the
    fixed-tree fp32 sum of exactly the peers whose select range covers ``r``. Zeros elsewhere
    contribute exact ``+0.0``.

    ``T == 0`` short-circuits on every rank without a collective. The decision is rank-independent
    (the token count is replicated over the TP group), so no rank can be left waiting.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, tp: int, group, lo: int, hi: int):  # type: ignore[override]
        import torch.distributed as dist

        T, n = int(x.shape[0]), int(x.shape[1])
        ctx.shape, ctx.group, ctx.slots, ctx.tp = (T, n), group, (lo, hi), tp
        if T == 0:
            return x.new_empty((0, (hi - lo) * n))
        if x.device.type == "meta":  # shape propagation (meta build, fake-tensor tracing): no wire
            return x.new_empty((T, (hi - lo) * n))
        # The destination is allocated FLAT and then viewed as [tp, T, n]: gloo's allgather refuses
        # an output whose rank differs from the input's, and the two allocations are the same
        # contiguous bytes, so NCCL sees no difference either.
        flat = x.new_empty(tp * T, n)
        dist.all_gather_into_tensor(flat, x.contiguous(), group=group)
        return flat.view(tp, T, n)[lo:hi].permute(1, 0, 2).reshape(T, (hi - lo) * n)

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        from .pik.allreduce import tree_reduce_scatter

        T, n = ctx.shape
        lo, hi = ctx.slots
        if T == 0:
            return g.new_empty((0, n)), None, None, None, None
        gbuf = g.new_zeros(ctx.tp, T, n)
        gbuf[lo:hi] = g.reshape(T, hi - lo, n).permute(1, 0, 2)
        dx = tree_reduce_scatter(gbuf.reshape(ctx.tp * T, n), group=ctx.group, root_dtype=g.dtype)
        return dx, None, None, None, None


def make_all_gather(placement: Placement) -> Callable[..., torch.Tensor]:
    """``collectives.all_gather`` at TP>1: rank-ordered last-dim concat with a reduce-scatter adjoint.

    ``all_gather(x[T, n], select=(lo, hi))`` returns ``[T, (hi-lo)*n]``; ``select=None`` is the whole
    group, ``[T, tp*n]``.
    """
    tp, _rank, group = _tp(placement)

    def all_gather(x: torch.Tensor, *, select: tuple[int, int] | None = None) -> torch.Tensor:
        lo, hi = (0, tp) if select is None else select
        if not (0 <= lo < hi <= tp):
            raise TpBytesError(f"select={select!r} is not a range of rank slots inside [0, {tp})")
        if x.dim() != 2:
            raise TpBytesError(f"all_gather takes a [T, n] activation, got shape {tuple(x.shape)}")
        return _AllGather.apply(x, tp, group, lo, hi)

    all_gather.__name__ = all_gather.__qualname__ = f"all_gather_tp{tp}"
    return all_gather


def make_kv_gather(placement: Placement, hk_total: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """``Attention.kv_gather`` for a row whose declared kv-head count is BELOW the TP degree.

    Decision 1 on the trainer side: the k/v projections are split into ``tp`` equal column blocks
    (the ordinary stride-1 grid), so this rank holds ``d * hk_total / tp`` columns -- a fraction of a
    kv head. The ``step = tp // hk_total`` ranks whose blocks make up head ``u = rank // step`` gather
    each other's blocks and nobody else's, which is exactly the activation the local attention core
    needs (``_set_local_dims`` sets ``num_kv_heads`` to the ACTIVATION count, 1 here).

    The engine does the other half of decision 1 -- it replicates the whole kv head onto every rank
    that shares it, because its paged KV cache is addressed by whole heads -- and therefore never
    installs this: its ``kv_gather`` stays ``identity``.
    """
    tp, rank, _group = _tp(placement)
    if hk_total < 1 or tp % hk_total != 0:
        raise TpBytesError(f"tp={tp} is not a multiple of the {hk_total} declared kv heads (cannot gather a head)")
    if hk_total >= tp:
        raise TpBytesError(f"{hk_total} kv heads at tp={tp}: nothing to gather, the head is whole on every rank")
    step = tp // hk_total
    u = rank // step
    gather = make_all_gather(placement)
    fn = functools.partial(gather, select=(u * step, (u + 1) * step))
    fn.__name__ = fn.__qualname__ = f"kv_gather_tp{tp}_heads{hk_total}"  # type: ignore[attr-defined]
    return fn


__all__ = ["TpBytesError", "make_all_gather", "make_kv_gather", "make_tp_copy"]
