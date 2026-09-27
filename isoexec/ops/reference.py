"""Family-owned reference bindings, assembled without loading accelerator kernels.

Every family exposes bindings(plan), returning the shared BoundOp carrier. The
assembler rejects duplicate operation claims. Reference implementation IDs remain
outside production numerical equivalence classes; OpTable selects them only for
an explicitly requested reference build.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..core.bindings import BoundOp
from ._families import FAMILIES

REFERENCE_FAMILIES = tuple(family.package for family in FAMILIES)


@dataclass(frozen=True)
class ReferencePlan:
    """The choices a reference table's CALLER makes, handed to every family unchanged.

    ``conventions`` names the gamma convention each ``norms.*`` op id is bound in, overriding
    ``ops/norms/reference.py::DEFAULT_NORM_CONVENTIONS`` per op. A flat table has no selector, so a
    caller that takes one states its choice here.

    ``leaves`` / ``leaf_dtype`` are the LEAF PLAN ``collectives.row_parallel`` folds, and are the
    caller's for the same reason: a ``Placement`` carries the plan, and a reference table built for one
    plan must not answer for another. ``None`` means the collectives family's own default
    (``ops/collectives/reference.py::REF_LEAVES``), read THERE rather than restated here -- restating
    it would make merely importing the assembler import a family facade and with it the arch table.

    ``selectors`` supplies per-op selection facts, such as the attention output gate.
    Each family validates and selects its own supported variants.

    The plan goes to every family and most ignore it. One call shape means this module holds no table
    of which family takes which argument, which is the second copy that would go stale.
    """

    conventions: Mapping[str, str] = field(default_factory=dict)
    leaves: int | None = None
    leaf_dtype: str | None = None
    selectors: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def family_bindings(family: str, plan: ReferencePlan) -> Mapping[str, BoundOp]:
    """The op ids ``ops/<family>/reference.py`` states, bound for ``plan``.

    Imported through ``__package__`` rather than spelled ``isoexec.ops.``, for the reason
    ``ops/_resolve.py::package_module`` gives: a second statement of where this tree is would be
    wrong first in exactly the case that matters, a vendored or renamed copy.
    """
    module = importlib.import_module(f"{__package__}.{family}.reference")
    return module.bindings(plan)


def reference_bindings(plan: ReferencePlan) -> dict[str, BoundOp]:
    """Every family's contribution, merged, refusing an op id two families both claim.

    A duplicate is not a merge conflict to resolve by import order -- it is two references for one
    op id, and which of them a table ends up holding would depend on the order of a tuple above.
    """
    out: dict[str, BoundOp] = {}
    owner: dict[str, str] = {}
    for family in REFERENCE_FAMILIES:
        for op, binding in family_bindings(family, plan).items():
            if op in out:
                raise ValueError(
                    f"reference_table: op id {op!r} is stated by both ops/{owner[op]}/reference.py "
                    f"({out[op].impl}) and ops/{family}/reference.py ({binding.impl}); one op "
                    f"id has one reference, and which of two a table held would depend on import order"
                )
            out[op], owner[op] = binding, family
    return out


__all__ = [
    "REFERENCE_FAMILIES",
    "ReferencePlan",
    "family_bindings",
    "reference_bindings",
]
