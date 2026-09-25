"""The plain-torch REFERENCE of the ``mm`` family: one GEMM with fp32 accumulation.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/mm/trainer.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

``mm:eager`` accumulates in fp32 over the WHOLE K and rounds ONCE, at the end. That is a different
function from ``collectives.row_parallel``, which folds a fixed leaf tree with a round at every leaf
boundary -- measured at the 9B o_proj the two disagree in 41.4% of bf16 elements. See
``ops/collectives/reference.py::ref_row_parallel``, which exists because of it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y = x @ w.T with fp32 accumulation, rounded to x's dtype (the mm family's boundary)."""
    return (x.to(torch.float32) @ w.to(torch.float32).t()).to(x.dtype)


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``."""
    del plan  # ``mm`` has one reference and no leaf plan: one fp32 accumulation over the whole K
    return {"mm": ReferenceBinding(ref_mm, "ref.mm")}


__all__ = [
    "bindings",
    "ref_mm",
]
