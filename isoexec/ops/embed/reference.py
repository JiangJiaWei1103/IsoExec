"""The plain-torch REFERENCE of ``embed.lookup``: the token embedding gather.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/embed/eager.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

``F.embedding`` on the logical ``lm.embed.weight`` sub-tensor. Under TP the host's ``shard()``
replaces it with the vocab-parallel gather plus a ``collectives.tree_all_reduce`` of the masked
partials: each row has exactly one non-zero addend, so the reduction is order-free and the result
equals the TP=1 gather bitwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_embed_lookup(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.embedding(ids, w)


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``."""
    del plan
    return {"embed.lookup": ReferenceBinding(ref_embed_lookup, "ref.embedding")}


__all__ = [
    "bindings",
    "ref_embed_lookup",
]
