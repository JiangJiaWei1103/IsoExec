"""The plain-torch REFERENCE of ``mlp.act``: the SwiGLU between the two MLP GEMMs.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/mlp/eager.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

``h = silu(gate) * (up + 0.0)``, gate/up bf16 out of the fc1 GEMMs and h bf16 into the fc2 GEMM.
``aten::silu`` on bf16 computes ``x * sigmoid(x)`` in fp32 opmath and rounds once; ``aten::mul``
rounds once more. NOT the single-round fp32 ``(silu(g.f32) * u.f32).bf16``, which differs in the
last bit for a measurable fraction of elements. Elementwise, so batch/prefix invariant by
construction, and bitwise-equal to mcore ``MLP.forward``'s local-spec glu at
``glu_linear_offset=0.0``.

The MoE entries pin ``act=silu_mul@1`` naming this function (A37), and ``ops/moe/reference.py``
imports it rather than restating it: one statement of the activation, bound at every site it runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return (F.silu(g.to(torch.float32)) * u.to(torch.float32)).to(g.dtype)


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``."""
    del plan
    return {"mlp.act": ReferenceBinding(ref_silu_mul, "ref.silu_mul")}


__all__ = [
    "bindings",
    "ref_silu_mul",
]
