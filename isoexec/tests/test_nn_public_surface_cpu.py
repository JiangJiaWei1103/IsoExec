"""L0 (CPU): a component this tier does not ship, written against the PUBLIC surface alone.

WHY THIS FILE EXISTS

``isoexec/nn/__init__.py`` argues at length that ``resolve`` is public so an author writing a
genuinely novel component has an honest option -- the alternative being a bare callable stamped
``provider="test"``, inline arithmetic with no owner in the identity report, or a private import
with a lint waiver. The argument was two thirds true. ``resolve`` published the stateless-arithmetic
fill path and ``attach_core`` is the adapter's own, but placement MOVEMENT -- the column-parallel
input wire and the row-parallel K-reduction, which every mixer needs and no mixer can compute for
itself -- had no public name at all. The one component that actually took the option reached into
``nn/_seams`` for them, said so in its own header, and was right.

So this file is the argument's test rather than its restatement, and it lives OUTSIDE
``isoexec/nn/tests/`` on purpose: a proof that an out-of-tier author can write a component is worth
nothing from inside the tier, where the private modules are one dot away and a fixture could supply
what the surface does not. :class:`ResidualProjector` below is out-of-tier in every sense the tier
can check -- defined outside the package, composing nothing from it, and
:func:`test_this_module_imports_nothing_private` reads this file's own import statements and refuses
any ``_``-prefixed name from ``isoexec``. If the public surface is ever narrowed back, this module
stops importing before it stops asserting.

What it does NOT prove: that the seams a component builds here MOVE the right bytes. That is
``test_moe_seams_cpu.py`` and ``test_accelerator_resolution_cpu.py``, which pin every impl id, every
version and both arch arms for each seam. This one proves only that an author can reach them.
"""

from __future__ import annotations

import ast
import pathlib

import pytest
import torch
from torch import nn

from isoexec.nn import (
    NO_MOVEMENT,
    Component,
    PlacementError,
    ResolvedOp,
    SeamError,
    Seams,
    place,
    resolve,
    resolved_ops,
)
from isoexec.schema import Axis, Placement, col, row

HIDDEN = 64
INNER = 128
SITE = "lm.layers.0.mixer"


def placement(tp: int = 1, *, side: str = "trainer", sp: bool = False, leaves: int = 8) -> Placement:
    """A ``Placement`` at the degree under test, spelled with public schema names only."""
    one = Axis(1, 0, None)
    group = object() if tp > 1 else None  # these tests never run a collective; a placement CARRIES one
    tp_axis = Axis(tp, 0, group)
    return Placement(
        # etp follows tp at ep=1: every rank tensor-shards every expert over the TP group.
        tp=tp_axis, ep=one, dp=one, pp=one, etp=tp_axis if tp > 1 else one, cp=one, side=side, leaves=leaves, sp=sp
    )


class ResidualProjector(Component):
    """A novel kind: one column-parallel expansion and one row-parallel contraction, no mixing.

    Not a component this tier ships and not a component it should -- the fleet holds no checkpoint
    of this kind -- which is exactly what makes it the right subject. Everything it needs it gets
    from ``isoexec.nn``'s public names: :class:`Component` for the contract, ``self.seams`` for the
    two wires, and ``resolve`` for the one piece of stateless arithmetic it runs.
    """

    SLOT_OPS = {"mm": "mm", "tp_copy": "collectives.tp_copy", "row_parallel": "collectives.row_parallel"}
    SLOTS = tuple(SLOT_OPS)

    def __init__(self, *, hidden: int = HIDDEN, inner: int = INNER, device: torch.device | str = "meta") -> None:
        super().__init__()
        self.hidden, self.inner = hidden, inner
        self.up = nn.Parameter(torch.empty((inner, hidden), dtype=torch.bfloat16, device=device))
        self.down = nn.Parameter(torch.empty((hidden, inner), dtype=torch.bfloat16, device=device))

    def tensor_axes(self):
        return {"up": col(units=self.inner), "down": row()}

    def facts(self):
        return {"kind": "residual_projector", "hidden": self.hidden, "inner": self.inner, "held_dtype": "bf16"}

    def _place(self, placement: Placement) -> None:
        # The placement-movement fill path, reached the way an in-tier component reaches it.
        seams = self.seams
        self.slots.tp_copy = seams.tp_copy()
        self.slots.row_parallel = seams.row_parallel()
        # The stateless-arithmetic fill path, through the family facade.
        self.slots.mm = resolve("mm", site=f"{self.site}.projections")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mm = self.slots.mm
        return self.slots.row_parallel(mm(self.slots.tp_copy(x), self.up), self.down)


def built(tp: int = 1, **kw) -> ResidualProjector:
    module = ResidualProjector()
    place(module, placement(tp=tp, **kw), prefix=SITE)
    return module


# -- the surface is reachable ----------------------------------------------------------------------


def test_an_out_of_tier_component_fills_every_slot_with_a_real_resolution():
    """No slot left to a bare callable, and nothing stamped ``provider="test"``.

    That stamp is the tier's own report that a substituted op is in the composition, and it exists
    so a test seam cannot become production. An author with no way to build a seam had two ways to
    produce it here -- a closure over ``torch.distributed`` for the wire, or no wire at all -- and
    the point of the public surface is that neither is necessary.
    """
    slots = resolved_ops(built())[SITE]
    assert set(slots) == set(ResidualProjector.SLOTS)
    assert all(isinstance(r, ResolvedOp) for r in slots.values())
    assert "test" not in {r.provider for r in slots.values()}
    assert slots["row_parallel"].op == "collectives.row_parallel"
    assert slots["tp_copy"].op == "collectives.tp_copy"


def test_a_seam_that_moves_nothing_is_recorded_rather_than_absent():
    """At tp=1 the wire is the identity, and it still FILLS the slot with the ``none`` impl id.

    A recorded "no seam here" and an absent entry read the same to a human and differently to a
    peer comparison. ``NO_MOVEMENT`` is public for this reader: a component asking whether its own
    seam moved anything -- ``nn.Attention`` asks it before offering its projections for packing --
    must be able to name the answer.
    """
    slots = resolved_ops(built(tp=1))[SITE]
    assert slots["tp_copy"].impl == NO_MOVEMENT
    assert slots["row_parallel"].impl != NO_MOVEMENT  # the leaf tree is a function of the leaf plan


def test_the_whole_seam_surface_is_reachable_without_a_component():
    """Every seam, built directly from a ``Placement`` -- the form a host walk or a test takes.

    ``Component.seams`` is the convenience; :class:`Seams` is the surface. A caller that has a
    placement and no component (a degree sweep proving what tp changes, a fixture) constructs one.
    """
    seams = Seams(placement(tp=1), SITE)
    for built_seam in (seams.tp_copy(), seams.tp_grad_sum(), seams.kv_gather(kv_heads=2), seams.sp_gather(),
                       seams.sp_scatter()):
        assert isinstance(built_seam, ResolvedOp) and built_seam.impl == NO_MOVEMENT
    assert isinstance(seams.row_parallel(), ResolvedOp)
    assert isinstance(seams.row_parallel(inside_sp_gather=True), ResolvedOp)
    # The context-parallel seam is the one builder that returns a PAIR, because the gather and the
    # core that performs it are one statement: at cp=1 the gather is the identity and the core it
    # was handed comes back untouched, which is what an out-of-tier attention row would see.
    gather, core = seams.cp_attention(None)
    assert isinstance(gather, ResolvedOp) and gather.impl == NO_MOVEMENT and core is None


def test_at_narrows_the_site_so_two_contractions_get_two_names():
    """``seams.at("fc1")`` is how a component whose PARTS take different seams says which part."""
    seams = Seams(placement(tp=1), SITE)
    assert seams.at("fc1").site == f"{SITE}.fc1"
    assert seams.at("fc1").at("shared").site == f"{SITE}.fc1.shared"
    assert seams.at("fc1").placement is seams.placement
    with pytest.raises(SeamError, match="non-empty part"):
        seams.at("")


def test_a_refusal_from_a_seam_names_the_site_the_component_was_placed_at():
    """The site is why the seam takes one: a refusal has to say WHERE, and only the walk knows."""
    with pytest.raises(SeamError, match=rf"{SITE}\.row_parallel: tp=4 must divide leaves=2"):
        Seams(placement(tp=4, leaves=2), SITE).row_parallel()


def test_seams_are_unavailable_before_placement_and_say_why():
    """There is nothing to build one from: a seam is a function of a ``Placement``."""
    with pytest.raises(PlacementError, match="apply_placement has not run"):
        _ = ResidualProjector().seams


# -- the surface is the WHOLE surface ----------------------------------------------------------------


def test_this_module_imports_nothing_private():
    """This file's own imports, read off its AST: no ``_``-prefixed name from ``isoexec``.

    The assertion this whole module exists to make. A component written outside the tier that has
    to reach into ``isoexec.nn._seams`` for its wire is a component whose author was handed a lint
    waiver instead of an API, and the tier docstring spends a paragraph refusing exactly that for
    the sibling fill path. Reading the AST rather than trusting the eye is what keeps the refusal
    true after an edit.
    """
    tree = ast.parse(pathlib.Path(__file__).read_text())
    private: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("isoexec"):
            if any(part.startswith("_") for part in (node.module or "").split(".")):
                private.append(node.module or "")
            private += [a.name for a in node.names if a.name.startswith("_")]
        elif isinstance(node, ast.Import):
            private += [a.name for a in node.names if a.name.startswith("isoexec") and "._" in a.name]
    assert private == [], f"this file reaches into private modules for: {private}"
