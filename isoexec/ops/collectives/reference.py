"""The plain-torch REFERENCE of ``collectives.row_parallel``: the leaf tree a K-reduction folds.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/collectives/tp_tree.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

This is the one reference in the tree that states an EXPRESSION TREE rather than a rounding
schedule, and :func:`ref_row_parallel` says at length why it cannot borrow ``ref_mm``: the leaf
count, the leaf boundaries, the leaf rounding point, the fold order and the one root round are what
the placement's leaf plan pins, and ``mm`` gets all five wrong.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


#: The leaf plan :func:`reference_table` states when its caller names no other -- the production
#: contract (``runtimes/eager/host.py::PIK_LEAVES``, i.e. ``ISOEXEC_PIK_LEAVES``'s default) with the
#: bf16 wire every shipped ``Placement`` carries.
REF_LEAVES = 8


REF_LEAF_DTYPE = "bf16"


def ref_row_parallel(*, leaves: int, leaf_dtype: str = REF_LEAF_DTYPE, tp: int = 1):
    """The fixed leaf tree a row-parallel K-reduction folds (o_proj, fc2), in plain torch.

    Why this op needs a reference of its own and cannot borrow ``ref_mm``. The reduction contract is
    the placement's LEAF PLAN, never its TP degree: K is cut into ``leaves`` fixed contiguous leaves,
    each leaf is summed in fp32 and ROUNDED to ``leaf_dtype``, and the leaves are folded by a fixed
    balanced binary tree in fp32 with a single round at the root. A rank at TP=C owns a contiguous
    subtree, so every C dividing the leaf count evaluates the same expression -- which is precisely
    what makes a TP=1 trainer bitwise equal to a TP=8 engine. ``mm`` is a different function: one
    fp32 accumulation over the whole K, one round, and no leaf rounding anywhere. Measured on an
    H100 at the 9B o_proj (K=N=4096, T=230, bf16 leaves, G=8), ``mm`` and the tree disagree in
    389,929 of 942,080 elements (41.4%), cancellation cases many ulps apart. The divergence is
    dominated by the contracted leaf rounding, not by the association order: with fp32 leaves the
    two agree in all but 0--1 elements.

    A REFERENCE, not a bitwise twin of the pik kernel. The leaf sums here are torch's own GEMM, not
    pik's MMA k-order, so the leaf VALUES differ from a live run exactly as every other entry in
    this module differs from the kernel it states. What this reproduces exactly is the expression
    tree -- the leaf count, the leaf boundaries, the leaf rounding point, the fold order and the one
    root round -- which is the part the contract pins and the part ``mm`` gets wrong.

    ``tp`` is the placement's degree, carried so the closure can refuse rather than answer. Above 1
    the cross-rank fold is a COLLECTIVE over leaf ranges this rank does not hold, and plain torch
    has no fixed-tree all-reduce to state it with; folding the local shard's ``leaves`` leaves would
    put the leaf boundaries at K_local/leaves and return plausible numbers for a different function.
    """
    if leaves < 1 or (leaves & (leaves - 1)) != 0:
        raise ValueError(f"ref_row_parallel: leaves must be a power of two, got {leaves}")
    if leaf_dtype not in ("bf16", "fp32"):
        raise ValueError(f"ref_row_parallel: leaf_dtype must be 'bf16' or 'fp32', got {leaf_dtype!r}")
    round_leaf = leaf_dtype == "bf16"

    def ref_row_parallel_leaf_tree(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if tp > 1:
            raise NotImplementedError(
                f"ref_row_parallel at tp={tp}: the cross-rank fold of the fixed tree is a collective "
                f"over leaf ranges this rank does not hold, and this module binds no collective. A "
                f"placement at tp>1 takes ops/collectives/tp_tree.py::make_row_parallel, which shard() "
                f"installs; the reference states the whole tree on one rank."
            )
        k = int(x.shape[-1])
        if k % leaves:
            raise ValueError(f"ref_row_parallel: K={k} is not divisible by leaves={leaves} (equal leaves)")
        lk = k // leaves
        parts = [
            x[..., j * lk : (j + 1) * lk].to(torch.float32) @ w[:, j * lk : (j + 1) * lk].to(torch.float32).t()
            for j in range(leaves)
        ]
        if round_leaf:  # the leaf is the rounding point the plan pins; the tree above it is fp32
            parts = [p.to(torch.bfloat16).to(torch.float32) for p in parts]
        while len(parts) > 1:  # combine_order: pairwise levels, left operand the lower leaf index
            parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
        return parts[0].to(x.dtype)  # the single root round, at every TP the tree admits

    return ref_row_parallel_leaf_tree


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``.

    ``leaves`` / ``leaf_dtype`` come off the PLAN because the leaf plan is the caller's -- a
    ``Placement`` carries it, and a reference table built for one plan must not silently answer for
    another, which is why they are pinned on the binding as well. A plan that names neither takes
    :data:`REF_LEAVES` / :data:`REF_LEAF_DTYPE`, which are this family's to state: the assembler
    would have to import this module at module scope to restate them, and then importing the
    assembler would import a family facade and with it the arch table.

    The impl id stays in the ``ref.*`` namespace. The registered ``pik_tree`` id would make this
    table's execution digest EQUAL to the sm90 kernel's, and that is the one comparison the
    reference must always lose: a reference that can digest the same as an accelerator while
    computing something else is how a CPU leaf tree once reported a GPU peer's digest.
    """
    leaves = REF_LEAVES if plan.leaves is None else plan.leaves
    leaf_dtype = REF_LEAF_DTYPE if plan.leaf_dtype is None else plan.leaf_dtype
    return {
        "collectives.row_parallel": ReferenceBinding(
            ref_row_parallel(leaves=leaves, leaf_dtype=leaf_dtype),
            "ref.leaf_tree",
            declares={"leaves": leaves, "leaf_dtype": leaf_dtype},
        )
    }


__all__ = [
    "REF_LEAF_DTYPE",
    "REF_LEAVES",
    "bindings",
    "ref_row_parallel",
]
