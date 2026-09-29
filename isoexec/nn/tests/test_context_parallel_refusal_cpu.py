"""Check CP admission, attention gather installation and unsupported component refusals. Per-site
records expose the gather, while the shared execution digest excludes this trainer-only
placement operation.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from isoexec.nn import Attention, Component, LatentAttention, PlacementError, place, resolved_ops
from isoexec.ops.table import OpTable
from isoexec.schema import Axis, Placement

from isoexec.nn.tests import _fixtures as F
from isoexec.nn.tests import _gdn_fixtures as GF
from isoexec.nn.tests import _moe_fixtures as MF

GROUP = object()

# Read the qualified two-rank CP implementation identity from its declaration.
CP_OP = "collectives.cp_gather"
CP_IMPL = "all_gather_unzigzag_fwd_sum_rs_bwd"
NO_MOVEMENT = "none"


def placement(cp: int, *, tp: int = 1, side: str = "trainer") -> Placement:
    """A ``Placement`` at the CP degree under test. ``Placement`` itself requires a trainer side and
    a live group for cp>1, so those are not what this file is testing."""
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, 0, GROUP if tp > 1 else None)
    return Placement(
        tp=tp_axis,
        ep=one,
        dp=one,
        pp=one,
        etp=tp_axis if tp > 1 else one,
        cp=Axis(cp, 0, GROUP if cp > 1 else None),
        side=side,
        leaves=8,
    )


def _placed_attention(cp: int, *, side: str = "trainer") -> Attention:
    module = F.component(F.spec())
    place(module, placement(cp, side=side), prefix=F.SITE, op_table=OpTable(mode="reference"))
    return module


def _record(module) -> dict[str, tuple]:
    """``{slot: (op, impl, sorted inputs)}`` -- the three things ``checks/execution.py`` folds."""
    return {
        slot: (r.op, r.impl, tuple(sorted((k, repr(v)) for k, v in r.inputs.items())))
        for slot, r in resolved_ops(module)[F.SITE].items()
    }




def test_attention_is_placed_at_cp_two_and_installs_the_gather():
    """Require the CP gather record and wrapped attention core at degree two."""
    assert Attention.CONTEXT_PARALLEL is not None
    attn = _placed_attention(cp=2)
    gather = attn.slots.resolved()["cp_gather"]
    assert (gather.op, gather.impl) == (CP_OP, CP_IMPL)
    assert dict(gather.inputs) == {"cp": 2}, "only the degree is the caller's; the layout is the impl's"
    assert gather.version == 1 and gather.provider == "ops.collectives"
    core = attn.slots.resolved()["core"]
    assert core.fn.cp_layout == "gather_full_keep_owned"
    # The callable that PERFORMS the gather says so, and it agrees with the slot that owns the
    # record -- which is what ``checks/execution.records_from_tree`` cross-checks rather than
    # emitting a second, input-less record for one movement.
    assert core.owns[CP_OP] == CP_IMPL and core.owns[core.op] == core.impl


def test_the_attention_core_s_own_resolution_does_not_move_across_the_cut():
    """What CP changes is which rank held the bytes, never which kernel reads them.

    If this ever fails, the seam has started selecting arithmetic, and the cp=2 trainer is no longer
    comparable to the cp=1 engine it is qualified against.
    """
    one, two = _placed_attention(cp=1), _placed_attention(cp=2)
    a, b = one.slots.resolved()["core"], two.slots.resolved()["core"]
    assert (a.op, a.impl, a.version, a.provider, dict(a.inputs)) == (b.op, b.impl, b.version, b.provider, dict(b.inputs))
    assert a.fn is not b.fn, "the cp=2 core is the wrapped one, or nothing gathers"


def test_an_engine_side_placement_records_the_identity_and_waits_for_its_core():
    """The side that never runs the seam still fills the slot, because an absent entry and a
    recorded 'no movement here' read the same to a human and differently to a peer."""
    engine = _placed_attention(cp=1, side="engine")
    assert engine.slots.resolved()["cp_gather"].impl == NO_MOVEMENT
    assert "core" in engine.slots.unfilled()




@pytest.mark.parametrize("kind", ["gdn", "moe"])
def test_a_kind_that_states_no_form_still_refuses_a_context_parallel_placement_by_name(kind):
    """Reject unsupported CP kinds with site-specific diagnostics."""
    module = {"gdn": GF.component(GF.spec()), "moe": MF.component(MF.spec())}[kind]
    with pytest.raises(PlacementError, match="context parallelism") as exc:
        place(module, placement(cp=2), prefix=F.SITE, op_table=OpTable(mode="reference"))
    message = str(exc.value)
    assert F.SITE in message, "a refusal at placement names the site the composition would run at"
    assert "cp=1" in message, "and says what to do instead"
    assert type(module).NO_CONTEXT_PARALLEL in message, "and says why THIS kind has none"


def test_the_absorbed_latent_row_states_no_form_either():
    """MLA has no qualified context-parallel gather and must refuse CP."""
    assert LatentAttention.CONTEXT_PARALLEL is None
    assert "attention.core.gqa" in LatentAttention.NO_CONTEXT_PARALLEL


def test_the_refusal_is_the_contract_s_and_not_each_kind_s_to_remember():
    """The base placement contract rejects undeclared CP forms for new component kinds."""

    class Novel(Component):
        SLOT_OPS: ClassVar[dict] = {"mm": "mm"}
        SLOTS = ("mm",)

        def facts(self):
            return {"kind": "novel"}

        def _place(self, placement):  # pragma: no cover - the refusal fires before this runs
            raise AssertionError("_place must not be reached at cp>1")

    assert Novel.CONTEXT_PARALLEL is None
    with pytest.raises(PlacementError, match="states no context-parallel form"):
        place(Novel(), placement(cp=2), prefix=F.SITE, op_table=OpTable(mode="reference"))


def test_a_kind_that_states_a_form_is_placed_rather_than_refused():
    """The declaration is a real door and not a comment: the refusal reads it, which is how the port
    that built the ``cp_gather`` seam turned it on by stating the form it built."""

    class WithForm(Component):
        SLOT_OPS: ClassVar[dict] = {}
        SLOTS: tuple = ()
        CONTEXT_PARALLEL = "gathers the full sequence and keeps this rank's rows"

        def facts(self):
            return {"kind": "with_form"}

        def _place(self, placement):
            self.saw_cp = placement.cp.size

    module = WithForm()
    place(module, placement(cp=2), prefix=F.SITE, op_table=OpTable(mode="reference"))
    assert module.saw_cp == 2




def test_the_record_comparison_is_sensitive_to_the_cut_now():
    """A CP=1 control pair matches; CP=1 versus CP=2 differs only in the gather binding."""
    control_a, control_b = _record(_placed_attention(cp=1)), _record(_placed_attention(cp=1))
    assert control_a == control_b

    cut = _record(_placed_attention(cp=2))
    differing = {slot for slot in control_a if control_a[slot] != cut[slot]}
    assert differing == {"cp_gather"}, f"the cut must reach the record, and only at the seam: {differing}"
    assert cut["cp_gather"][:2] == (CP_OP, CP_IMPL)
    assert control_a["cp_gather"][:2] == (CP_OP, NO_MOVEMENT)
    # ...and the CP degree is in the record now, where it was in nothing at all before.
    assert "cp" in {key for record in cut.values() for key, _ in record[2]}


def test_the_whole_model_digest_folds_equal_across_the_cut_and_that_is_the_claim():
    """The trainer-only CP seam is placement-scoped, so shared execution identity remains equal
    across the cut.
    """
    from isoexec.checks.execution import PLACEMENT_SCOPED, execution_view, records_from_tree
    from isoexec.core.registry_build import build_registry

    assert CP_OP in PLACEMENT_SCOPED
    registry = build_registry()
    one, two = records_from_tree(_placed_attention(cp=1)), records_from_tree(_placed_attention(cp=2))
    # The records differ -- that is the test above -- and the folded view does not.
    assert {(r.op, r.impl) for r in one} != {(r.op, r.impl) for r in two}
    assert CP_IMPL in {r.impl for r in two}
    assert execution_view(one, registry) == execution_view(two, registry)
    assert CP_OP not in execution_view(two, registry)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
