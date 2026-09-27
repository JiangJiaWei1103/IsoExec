"""The plain-torch REFERENCE of ``residual.add.*``: the two residual joins.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd, no kernel
and no runtime import. It is NOT bitwise with the kernel beside it (``ops/residual/eager.py``) and must never be able
to pass for one; ``ops/reference.py`` says why. It is what the L0/L1 CPU tests and the R8 seam
gate compare against, and what an explicit reference OpTable binds.

``h_out = h_in + sublayer_out``, both bf16, ONE aten add (fp32 opmath, one bf16 round). The sublayer
output is cast to ``h.dtype`` at its boundary (``boundary_out_dtype``) and the add rounds once; the
cast is a no-op when y is already bf16. Elementwise, so batch/prefix invariant by construction, and
bitwise-equal to Megatron's ``bias_dropout_add`` fused path at p=0 (same aten graph, R8) -- which is
how the bridge-built oracle and the unified model agree at the seam.

ONE function, bound under BOTH op ids. ``residual.add.attn`` and ``residual.add.mlp`` are two SITES
of one arithmetic statement, and a second copy of ``h + y`` is a second thing to keep equal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...core.bindings import BoundOp

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_residual_add(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``h + y`` in the residual dtype: the sublayer output is cast to ``h.dtype`` at its boundary
    (``boundary_out_dtype``), then ONE bf16-rounded add. (A no-op cast when y is already bf16.)"""
    return h + y.to(h.dtype)


def bindings(plan: "ReferencePlan") -> dict[str, BoundOp]:
    """This family's contribution to ``ops/reference.py::reference_bindings``: ONE function, two sites."""
    del plan
    return {
        op: BoundOp(op, "ref.add", None, "ops.reference", fn=ref_residual_add)
        for op in ("residual.add.attn", "residual.add.mlp")
    }


__all__ = [
    "bindings",
    "ref_residual_add",
]
