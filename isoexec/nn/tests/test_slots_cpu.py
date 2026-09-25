"""The slot mechanism: what a slot yields, what it records, and what it refuses.

Three properties carry the design, and each has a test here: a slot is never ``None``; a slot filled
by assigning a bare callable is recorded as ``test`` and therefore visible; and the slot set is
CLOSED, so a typo is an error at the assignment rather than a silently dead attribute nothing reads.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.reference import reference_table
from isoexec.nn import OpResolutionError, RMSNorm, resolve, resolved_ops, verify_placed
from isoexec.nn._slots import OpSlots, ResolvedOp, SlotError, Unbound, UnfilledSlotError
from isoexec.nn.component import PlacementError
from isoexec.nn.inspect import InventoryError

from . import _fixtures as F


def test_an_unfilled_slot_raises_naming_the_site_the_slot_and_the_verb():
    slots = OpSlots({"core": "attention.core.gqa"}, site="lm.layers.0.mixer")
    assert isinstance(slots.core, Unbound)  # a callable, never None
    with pytest.raises(UnfilledSlotError, match=r"lm\.layers\.0\.mixer\.core: .*apply_placement"):
        slots.core(1, 2, 3)


def test_the_site_is_stamped_on_the_sentinels_when_placement_records_it():
    slots = OpSlots({"core": "attention.core.gqa"}, site="<unplaced>")
    slots.site = "lm.layers.7.mixer"
    with pytest.raises(UnfilledSlotError, match="lm.layers.7.mixer.core"):
        slots.core()


def test_the_slot_set_is_closed():
    slots = OpSlots({"core": "attention.core.gqa"}, site="s")
    with pytest.raises(SlotError, match="'kore' is not one of the declared slots"):
        slots.kore = len
    with pytest.raises(SlotError):
        _ = slots.kore


def test_a_bare_callable_is_recorded_as_a_test_substitution():
    """A substituted op has to be VISIBLE; it must never pass for what the resolver would have put here."""
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    assert attn.slots.resolved()["core"].provider == "ops.reference"

    def fake_core(q, k, v, cu, max_q, scale):
        return torch.zeros_like(q)

    attn.slots.core = fake_core
    record = attn.slots.resolved()["core"]
    assert record.provider == "test" and record.op == "attention.core.gqa"
    assert record.impl.endswith("fake_core") and record.fn is fake_core
    assert resolved_ops(attn)[F.SITE]["core"].provider == "test"


def test_a_slot_holds_a_callable_or_a_resolution_and_nothing_else():
    slots = OpSlots({"core": "attention.core.gqa"}, site="s")
    with pytest.raises(TypeError, match="a slot holds a callable or a ResolvedOp"):
        slots.core = 3


def test_inputs_are_the_values_the_callable_was_built_with_and_are_immutable():
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(tp=1), site=F.SITE)
    rope = attn.slots.resolved()["qk_rope"]
    assert dict(rope.inputs) == {"style": "neox", "rotary_dim": 16, "theta": F.ROPE_THETA}
    with pytest.raises(TypeError):
        rope.inputs["style"] = "interleaved"


def test_a_composed_stage_reports_every_op_it_owns():
    """The q/k norm and the rotation are ONE stage; the ids come off the callable, not a declaration."""
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    assert attn.slots.resolved()["qk_rope"].ops == ("rope.apply", "norms.qk")
    assert attn.slots.resolved()["qk_norm"].impl == "ref.qk_zero_centered"

    bare = F.component(F.spec(qk_norm=None))
    bare.apply_placement(F.placement(), site=F.SITE)
    assert bare.slots.resolved()["qk_rope"].ops == ("rope.apply",)
    assert "qk_norm" in bare.slots.unfilled()


def test_owns_has_one_home_and_it_is_the_callable():
    """``owns`` is a PROPERTY over ``fn.owns``, so the record and the stage cannot state it apart.

    It used to be a field as well, filled by the resolvers and dropped by every component that
    built a stage around the callable they returned -- the GDN trainer core's record said it owned
    nothing while its stage owned three op ids, and the reference-arm ``qk_rope`` said nothing while
    its stage owned two. The digest reads ``fn.owns`` (``checks/execution._owned_impl`` takes the
    IMPL each owned op is computed with from there, which is what decides its twin class), so the
    field was the copy that could be wrong without anything noticing.
    """
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    stage = attn.slots.resolved()["qk_rope"]
    assert dict(stage.owns) == dict(stage.fn.owns) == {"rope.apply": "ref.rope", "norms.qk": "ref.qk_zero_centered"}
    assert tuple(stage.owns) == stage.ops

    # And a resolution that owns nothing answers an empty map rather than an absent one.
    assert dict(attn.slots.resolved()["mm"].owns) == {}
    # A property, not a field: there is no second place to write a different answer into.
    with pytest.raises(AttributeError):
        object.__setattr__(stage, "owns", {"x": "y"})


def test_a_slot_refuses_a_resolution_for_an_op_it_does_not_declare():
    """``SLOT_OPS`` is a contract, not decoration, and the slot is where it is enforced.

    Two sentences, because a fused stage is honest and an equality would call it a violation. The
    first: the callable must COMPUTE this slot's op. The second: the record's own op -- the owner
    record ``records_from_tree`` emits for this site -- must be one this component has a slot for,
    which is what a fusion always is and what a core from another kind never is.
    """
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    rope = attn.slots.resolved()["qk_rope"]

    # (1) computes another op entirely.
    with pytest.raises(SlotError, match="takes 'attention.core.gqa'"):
        attn.slots.core = ResolvedOp("gdn.core", "cpr", 1, "runtimes.vllm", {}, len)

    # (2) computes this slot's op, but answers under an op id this kind does not run. Rule (1)
    # alone admits it, which is why there are two.
    def stage(*a, **k):
        return None

    stage.owns = {"gdn.core": "x", "attention.core.gqa": "x"}
    with pytest.raises(SlotError, match="is no slot of"):
        attn.slots.core = ResolvedOp("gdn.core", "x", 1, "runtimes.vllm", {}, stage)

    # The fused stage the rule is shaped around still goes in: its op is ``norms.qk``, the slot
    # declares ``rope.apply``, and the component has a slot for both.
    attn.slots.qk_rope = rope


def test_version_is_none_where_the_provider_declares_none():
    """A fabricated version would compare EQUAL to a peer's real v1 kernel. None cannot."""
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    assert attn.slots.resolved()["mm"].version is None  # the torch references carry no version
    assert attn.slots.resolved()["tp_copy"].version is None  # no movement at tp=1


def test_an_engine_leaves_the_core_unbound_for_attach_core():
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(side="engine"), site=F.SITE)
    waiting = verify_placed(attn)[F.SITE]
    assert "attach_core" in waiting["core"]
    with pytest.raises(UnfilledSlotError, match="attach_core"):
        attn.slots.core()

    # The SLOT refuses a resolution for another op id -- one contract, at the one place every
    # injection point writes through, rather than a copy inside each ``attach_core``.
    with pytest.raises(SlotError, match="takes 'attention.core.gqa'"):
        attn.attach_core(ResolvedOp("gdn.core", "cpr", 1, "runtimes.vllm", {}, len))
    paged = ResolvedOp("attention.core.gqa", "torch_varlen_fa3_ns1_paged", 1, "runtimes.vllm", {"num_pages": 4}, len)
    attn.attach_core(paged)
    assert attn.slots.resolved()["core"] is paged
    with pytest.raises(PlacementError, match="already filled"):
        attn.attach_core(paged)


def test_a_trainer_resolves_its_own_core_and_attach_core_refuses_to_replace_it():
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(side="trainer"), site=F.SITE)
    assert verify_placed(attn)[F.SITE] == {}
    with pytest.raises(PlacementError, match="already filled"):
        attn.attach_core(ResolvedOp("attention.core.gqa", "x", 1, "runtimes.vllm", {}, len))


def test_an_ungated_row_says_that_nothing_fills_the_gate():
    attn = F.component(F.spec(out_gate=None))
    attn.apply_placement(F.placement(), site=F.SITE)
    assert verify_placed(attn)[F.SITE] == {"gate": "nothing does: this row has no output gate"}


@pytest.mark.parametrize("tp", [1, 2])
def test_the_row_parallel_seam_resolves_the_leaf_tree_at_every_tp(tp):
    """The K-reduction is a function of the LEAF PLAN, not of the TP degree.

    At TP=1 one rank owns the whole tree -- `leaves` GEMMs each rounded to `leaf_dtype`, folded in
    fp32, one root round -- which is exactly what makes a TP=1 trainer bitwise equal to a TP=8
    engine. Recording `mm` here (one fp32 accumulation over the whole K, no leaf rounding) named a
    DIFFERENT function: 41.4% of bf16 elements differ at the 9B o_proj on an H100.
    """
    attn = F.component(F.spec())
    placement = F.placement(tp=tp)
    attn.apply_placement(placement, site=F.SITE)
    assert "row_parallel" not in verify_placed(attn)[F.SITE]  # filled, at both degrees
    seam = attn.slots.resolved()["row_parallel"]
    assert seam.op == "collectives.row_parallel"
    assert attn.slots.resolved()["mm"].impl == "ref.mm" and seam.impl != "ref.mm"  # never mm under this id
    assert seam.fn is not attn.slots.mm
    assert dict(seam.inputs) == {"tp": tp, "leaves": placement.leaves, "leaf_dtype": placement.leaf_dtype}
    # A non-accelerator host runs the plain-torch statement of that plan and records it under the
    # REFERENCE's own impl id, with no version. Recording `pik_tree` here was a false-equal: that id
    # is registry-declared with a twin class, so a CPU reference folded to the same twin class and
    # the same declared inputs as a peer's real SM90 kernel and digested equal to it.
    assert seam.provider == "ops.reference" and seam.version is None
    assert seam.impl == reference_table()["collectives.row_parallel"].impl_id == "ref.leaf_tree"
    assert seam.impl != "pik_tree"


def test_the_cpu_row_parallel_reference_cannot_digest_equal_to_a_peers_pik_tree():
    """The comparison a reference must always LOSE, at the one op where it was winning it.

    Folded per op, a record's twin class and its declared inputs are what the two peers compare --
    the provider and the version ride along and are not hashed. `pik_tree` carries the declared twin
    class `collectives.row_parallel.pik_tree`, so a CPU reference that recorded that id produced a
    byte-identical entry to a real SM90 o_proj/fc2. `ref.leaf_tree` is declared by no `spec.py`,
    which `checks/execution.py::_declared` admits from the reference provider as a class of ONE.
    """
    from isoexec.checks.execution import REFERENCE_PROVIDER, Record, per_op_digests
    from isoexec.core.registry_build import build_registry

    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    seam = attn.slots.resolved()["row_parallel"]
    registry = build_registry()

    def digest(impl, provider):
        record = Record(F.SITE, seam.op, impl, None, provider, dict(seam.inputs))
        return per_op_digests([record], registry)[seam.op]

    peer = digest("pik_tree", "ops.collectives")  # what an SM90 trainer or engine records
    assert digest(seam.impl, seam.provider) != peer
    assert digest("pik_tree", REFERENCE_PROVIDER) == peer  # the false-equal, spelled out


def test_an_unplaced_component_is_refused_by_the_inspection_walk():
    attn = F.component(F.spec())
    with pytest.raises(InventoryError, match="was never placed"):
        resolved_ops(attn)
    with pytest.raises(InventoryError, match="was never placed"):
        verify_placed(attn)


def test_a_forward_before_placement_refuses_as_an_installation_mistake():
    norm = RMSNorm(hidden=F.HIDDEN, device="cpu")
    with pytest.raises(UnfilledSlotError, match=r"RMSNorm.*\.norm"):
        norm(torch.zeros(2, F.HIDDEN, dtype=torch.bfloat16))


def test_a_norms_convention_selects_the_implementation_that_states_it():
    """Both conventions resolve, and each gets the function that reads its gammas.

    ``rms`` and ``rms_zero_centered`` are two functions of one set of gamma bytes, so the convention
    a component was constructed with SELECTS between the implementations ``ops/reference.py``
    states -- it is not a test of a single binding that happened to be in the table. The impl id is
    asserted because that is what a peer compares: two hosts agreeing on the op id and disagreeing
    here is the +-1 checkpoint-mapping bug, which produces plausible numbers.
    """
    resolved = {}
    for convention in ("rms_zero_centered", "rms"):
        norm = RMSNorm(hidden=F.HIDDEN, convention=convention, role="pre_attn", device="cpu")
        norm.apply_placement(F.placement(), site=f"{F.NS}.pre_attn_norm")
        resolved[convention] = norm.slots.resolved()["norm"]
    assert {c: r.impl for c, r in resolved.items()} == {"rms_zero_centered": "ref.rms_zero_centered", "rms": "ref.rms"}
    assert {r.inputs["convention"] for r in resolved.values()} == {"rms_zero_centered", "rms"}
    assert resolved["rms"].fn is not resolved["rms_zero_centered"].fn
    assert {r.provider for r in resolved.values()} == {"ops.reference"}


def test_a_norm_refuses_a_convention_no_implementation_states():
    """Selection is not a fallback: the refusal names the op, the ask, and what is on offer.

    ``RMSNorm``'s own constructor closes the set it admits, so the convention that nothing states
    reaches ``resolve`` through the door an author of a component this tier does not ship uses --
    and gets the same sentence there.
    """
    with pytest.raises(ValueError, match=r"convention must be one of"):
        RMSNorm(hidden=F.HIDDEN, convention="rms_ones_centered", role="pre_attn", device="cpu")
    with pytest.raises(OpResolutionError, match=r"no reference binding in norm convention"):
        resolve("norms.rms.pre_attn", site=f"{F.NS}.pre_attn_norm.norm", convention="rms_ones_centered")
    with pytest.raises(OpResolutionError, match=r"on offer: \('rms_zero_centered', 'rms'\)"):
        resolve("norms.rms.final", site=f"{F.NS}.final_norm.norm", convention="gated_rms")
