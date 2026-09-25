"""Every v1 op id bound to its plain-torch REFERENCE, assembled from the families that state them.

This is the reference half of ``isoexec.nn``'s one resolution call, and it is the mirror of
``ops/_resolve.py``: that module routes an op id to the family whose kernels serve it on the live
arch, and this one asks every family for the plain-torch statement of the op ids it owns. The two
halves answer the same question about the same op ids, from the same nine directories, which is the
whole point of putting them there -- a family's accelerator domain (``resolve.py``), its production
trainer callables (``eager.py`` / ``trainer.py``) and its reference (``reference.py``) are now three
files you read together instead of three tiers you correlate.

ONE PROTOCOL, NINE FAMILIES. Each ``ops/<family>/reference.py`` exposes ``bindings(plan)``, returns
the op ids it states, and is the only place those ids' references are written down. This module
knows no family's op ids and no family's arithmetic; it hands over the plan, merges, and refuses a
second claim on one op id. A family that grows an op id needs no edit here, and an op id two
families both claim fails loudly here rather than resolving to whichever import ran last.

WHAT A REFERENCE IS FOR, AND WHAT IT MUST NEVER BE ABLE TO DO. These are the semantic statements of
the op ids -- readable eager torch, no kernel, no runtime import -- and they are one half of a
bitwise-equality claim rather than decoration. They are NOT bitwise with the kernels they state, and
a reference that could pass for a kernel is worse than no reference at all: an earlier bug had a CPU
reference digest byte-identical to a GPU peer's because the leaf tree the reference folded was not
recorded, so the two sides agreed while computing different functions. That is why
``collectives.row_parallel`` binds ``ref.leaf_tree`` and not the registered ``pik_tree`` id, and why
its leaf plan is PINNED on the binding: the impl id and the pins are what keep this table's
execution digest unequal to an accelerator's, on purpose and by construction.

Nothing here is arch-dispatched and nothing here imports a kernel. ``ops/_dispatch.py`` is not
consulted, because a reference is what a host runs when no kernel was selected -- ``nn/_resolve.py``
takes this arm exactly when ``accelerator_provider`` answers ``None``.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field

from .binding import ReferenceBinding

#: The families that state a reference, in the order their op ids read in a forward. Each names a
#: package under this one whose ``reference.py`` exposes ``bindings(plan)``.
#:
#: ``collectives`` is here and absent from ``ops/_resolve.py::FAMILY_PACKAGES``, and both are right:
#: a collective is RESOLVED from the placement (``nn/_seams.py`` builds it from the degree it was
#: handed, so no arch table answers for it), but a flat reference table still has to BIND one,
#: because ``common/linear.py::row_parallel_fn`` looks ``collectives.row_parallel`` up by op id and
#: an unbound id there silently ran plain ``mm`` -- a different function at every o_proj and fc2.
REFERENCE_FAMILIES: tuple[str, ...] = (
    "embed",
    "norms",
    "attention",
    "gdn",
    "mlp",
    "moe",
    "residual",
    "mm",
    "collectives",
    "logprobs",
)


@dataclass(frozen=True)
class ReferencePlan:
    """The choices a reference table's CALLER makes, handed to every family unchanged.

    Two of them, and each is a property of the caller rather than of the arithmetic:

    ``conventions`` names the gamma convention each ``norms.*`` op id is bound in, overriding
    ``ops/norms/reference.py::DEFAULT_NORM_CONVENTIONS`` per op. A flat table has no selector --
    ``common/Stack`` and the runtime hosts are handed one and look up by op id -- so a caller that
    takes one states its choice here, while ``isoexec.nn.resolve`` selects out of the same entries
    per component. It replaced a ``gated_out_zero_centered`` flag, which asked this one question for
    one op id in a vocabulary of its own.

    ``leaves`` / ``leaf_dtype`` are the LEAF PLAN ``collectives.row_parallel`` folds. They are the
    caller's for the same reason: a ``Placement`` carries the plan, and a reference table built for
    one plan must not answer for another. ``None`` means the collectives family's own default
    (``ops/collectives/reference.py::REF_LEAVES``), which is read THERE rather than restated here --
    this module would otherwise have to import a family at module scope, and then merely importing
    the assembler would import a family facade and with it the arch table.

    It is passed to every family and most families ignore it. That is deliberate -- one call shape
    means this module holds no table of which family takes which argument, which is the second copy
    that would go stale the first time a family grew a choice.
    """

    conventions: Mapping[str, str] = field(default_factory=dict)
    leaves: int | None = None
    leaf_dtype: str | None = None


def family_bindings(family: str, plan: ReferencePlan) -> Mapping[str, ReferenceBinding]:
    """The op ids ``ops/<family>/reference.py`` states, bound for ``plan``.

    Imported through ``__package__`` rather than spelled ``isoexec.ops.``, for the reason
    ``ops/_resolve.py::package_module`` gives: a second statement of where this tree is would be
    wrong first in exactly the case that matters, a vendored or renamed copy.
    """
    module = importlib.import_module(f"{__package__}.{family}.reference")
    return module.bindings(plan)


def reference_bindings(plan: ReferencePlan) -> dict[str, ReferenceBinding]:
    """Every family's contribution, merged, refusing an op id two families both claim.

    A duplicate is not a merge conflict to resolve by import order -- it is two references for one
    op id, and which of them a table ends up holding would depend on the order of a tuple above.
    """
    out: dict[str, ReferenceBinding] = {}
    owner: dict[str, str] = {}
    for family in REFERENCE_FAMILIES:
        for op, binding in family_bindings(family, plan).items():
            if op in out:
                raise ValueError(
                    f"reference_table: op id {op!r} is stated by both ops/{owner[op]}/reference.py "
                    f"({out[op].impl_id}) and ops/{family}/reference.py ({binding.impl_id}); one op "
                    f"id has one reference, and which of two a table held would depend on import order"
                )
            out[op], owner[op] = binding, family
    return out


def reference_table(
    *,
    conventions: Mapping[str, str] | None = None,
    leaves: int | None = None,
    leaf_dtype: str | None = None,
):
    """Every v1 op id bound to its torch reference, as a flat ``OpTable`` -- the STACK's adapter.

    THIS IS THE BOUNDARY, AND IT IS THE ONLY LINE OF THE REFERENCE ARM THAT NAMES ``OpTable``. What
    the arm states is :func:`reference_bindings`: a mapping of op id to :class:`ReferenceBinding`,
    the carrier ``ops/binding.py`` owns, which is what ``isoexec.nn`` resolves out of. An ``OpTable``
    is the HOST TABLE's type -- the flat mapping a ``common/Stack`` module looks its ops up in by
    name -- and the tiers still on the Stack (``common/``, ``runtimes/eager``, ``runtimes/fsdp*``,
    and the L0/L1 fixtures that build an incumbent to compare against) need one. So they get one
    HERE, by conversion, at the moment they ask for it; the component tier never sees it, and this
    function goes with the Stack.

    The arguments are :class:`ReferencePlan`'s, kept as keywords because this is the call every
    L0/L1 test, the R8 seam gate and the CPU smoke forward already make. ``gdn.core`` OWNS
    ``gdn.l2norm`` and ``gdn.gating`` here, like the production fused kernel, so a table built from
    this module skips the same steps the eager host skips.

    An op id no family states is simply absent, and ``OpTable`` refuses a lookup of it by name; a
    norm convention no family states refuses in ``ops/norms/reference.py``, naming the op, the
    convention asked for and the ones on offer. Neither falls back to a neighbouring binding.
    """
    from ..core.bindings import OpBinding, OpTable

    bound = reference_bindings(ReferencePlan(dict(conventions or {}), leaves, leaf_dtype))
    return OpTable(
        {op: OpBinding(b.fn, b.impl_id, owns=dict(b.owns), pins=dict(b.declares)) for op, b in bound.items()}
    )


__all__ = [
    "REFERENCE_FAMILIES",
    "ReferencePlan",
    "family_bindings",
    "reference_bindings",
    "reference_table",
]
