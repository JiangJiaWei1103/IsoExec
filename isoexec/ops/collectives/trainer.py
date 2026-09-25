"""The trainer's fixed-tree collectives at TP=1, beside the family whose op ids they carry.

``collectives.row_parallel`` and ``collectives.tree_all_reduce`` as the eager trainer runs them:
``pik.linear.row_parallel_linear`` over the process's leaf plan, and ``pik.allreduce.tree_all_reduce``
over the same fixed tree. ``_identity`` is the default of the ``tp_copy`` seam -- what a TP=1
placement and every engine leave in place.

Moved here verbatim from ``runtimes/eager/host.py``; see ``ops/norms/eager.py`` for why. Only the
two function-local imports of this package's own modules changed, from the host's path to a sibling.

``nn/_seams.py`` does NOT resolve through this module: a seam is a function of a ``Placement``, so
the component tier builds its collectives from ``ops/collectives/tp_tree.py`` for the placement it
was handed rather than taking a TP=1 closure someone else built. What lives here is the trainer
table's half of the same arithmetic, which the shared expert's default argument still names.
"""

from __future__ import annotations

import torch


def _identity(x):
    """The default of the ``tp_copy`` seam: what a TP=1 placement and every engine leave in place."""
    return x


def _pik_plan():
    from .pik_tp_invariant import get_plan

    return get_plan()


class _RowParallelFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return _row_parallel_forward(x, w)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = torch.ops.aten.mm.out(dy, w, out=torch.empty(dy.shape[0], w.shape[1], dtype=dy.dtype, device=dy.device))
        dw = torch.ops.aten.mm.out(
            dy.t(), x, out=torch.empty(dy.shape[1], x.shape[1], dtype=dy.dtype, device=dy.device)
        )
        return dx, dw


def _row_parallel_forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from pik.linear import (
        row_parallel_linear,  # type: ignore  # vendored pik, registered by ensure_pik()
    )

    with torch.no_grad():
        return row_parallel_linear(
            x, w, None, plan=_pik_plan(), tp_size=1, tp_rank=0, k_full=int(w.shape[1]), group=None, out_dtype=x.dtype
        )


def row_parallel_trainer(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``collectives.row_parallel`` at TP=1: ``pik.linear.row_parallel_linear`` with the trainer's
    plan (G=8 bf16 leaves, fp32 tree, one bf16 root round) -- what ``_pik_row_forward`` runs for every
    non-expert RowParallelLinear (attn o_proj, GDN out_proj, dense fc2, shared-expert fc2)."""
    x = x.contiguous()
    if x.requires_grad or w.requires_grad:
        return _RowParallelFn.apply(x, w)
    return _row_parallel_forward(x, w)


def tree_all_reduce_trainer(partial: torch.Tensor, group=None) -> torch.Tensor:
    """Reduce leaf partials with the same fixed tree used by row-parallel projections."""
    from .pik_bootstrap import ensure_pik

    ensure_pik()
    from pik.allreduce import (
        tree_all_reduce,  # type: ignore  # vendored pik, registered by ensure_pik()
    )

    return tree_all_reduce(partial, group=group)


__all__ = ["row_parallel_trainer", "tree_all_reduce_trainer"]
