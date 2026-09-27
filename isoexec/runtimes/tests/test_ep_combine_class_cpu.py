"""``shard()``'s expert-parallel invariance gate, and the fact that it is LIVE.

What EP invariance rests on is that a token's ``k`` expert contributions are folded over ascending
GLOBAL expert ids in an fp32 accumulator with one narrowing at the end. Move the order or narrow the
accumulator and the same weights produce different bits at a different expert layout -- which is the
whole divergence the EP proof exists to exclude.

That fact has a name: twin class ``moe.combine.korder_fp32``, whose members are the impls of
``moe.combine`` proved bitwise-equal under exactly it, and whose battery ``core/registry.TWIN_PROOFS``
points at. ``validate_placement`` now checks MEMBERSHIP of that class.

It used to compare two pins, ``order`` and ``accum``, against the family constants. Both comparisons
were DEAD: the eager host stopped writing those pins and ``ops/moe/moe_sm90/spec.py`` declares
neither an input, so ``cpins.get(key, DEFAULT)`` returned the default on every table any host
assembles and neither branch could be reached. A gate nobody can trip is not a gate, so the last
test here is the one that matters most -- it trips it.
"""

from __future__ import annotations

import pytest

from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.schema import Axis, Placement

#: A process-group handle sentinel. Nothing here runs a collective; ``ep>1`` only has to CARRY one.
GROUP = object()

#: The ONE spelling of the EP fold movement, which ``make_ep_combine`` records as a pin.
from isoexec.nn.moe import EP_FOLD as _EP_FOLD  # noqa: E402
from isoexec.tests.incumbent import shard as incumbent_shard
from isoexec.tests.incumbent import table as incumbent_table

#: The arch of the node these proofs run on, and the only one ``ops/_dispatch.FAMILIES`` has rows for.
ACCELERATOR = "sm90"


@pytest.fixture(autouse=True)
def _reference_norms(monkeypatch):
    """Pin the non-accelerator arch while this file builds ``trainer_op_table``.

    The gate under test is arch-independent: ``moe.combine`` is bound by
    ``runtimes/eager/host.py`` and by nothing else -- ``ops/moe/moe_sm90/integration.bind`` rebinds
    ``moe.expert_mlp`` and touches no combine -- so the impl id ``validate_placement`` judges is
    ``pik_leaf_tree`` on either arch. What IS arch-dependent is an unrelated neighbour:
    ``trainer_op_table`` ends with ``bind_arch_impls``, and on ``sm90`` that reaches
    ``norms_sm90.bind``, which has no forward for the 32-wide GDN value head this synthetic fixture
    carries and refuses the whole table before the combine is ever looked at. That refusal is a
    fixture-versus-kernel-recipe mismatch, not a fact about EP invariance, and without this pin it
    would decide whether this file runs at all on the 8xH100 node.

    The pin is ``ops/_dispatch.ARCH``, the ONE attribute ``_dispatch.selected`` reads, and the same
    seam ``isoexec/nn/tests/conftest.py`` and ``runtimes/eager/tests/test_leaf_plan_pins_cpu.py``
    use. It does not SILENCE the accelerator refusal:
    :func:`test_the_only_arch_dependence_is_the_norm_recipe_and_it_is_not_the_combine` asserts, at
    ``sm90``, both that the refusal is the norm-width one and that the combine binding reaching the
    gate is unchanged -- so the day ``norms_sm90`` grows a 32-wide forward, that test fails and
    points back here to take the pin out.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)


def _placement(ep: int = 4) -> Placement:
    """``ep>1`` at ``etp=1`` -- the only expert grid a ``Placement`` admits (its ``__post_init__``
    refuses ep>1 together with etp>1, so this is not a choice this file makes)."""
    one = Axis(1, 0, None)
    return Placement(
        tp=one, ep=Axis(ep, 0, GROUP), dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8
    )


def _table() -> OpTable:
    """The shipped trainer composition for the tiny MoE config."""
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    return trainer_op_table(tiny_configs()["tiny_moe"])


def _reference_expert_mlp() -> OpBinding:
    """``ops/reference.py``'s expert region, so the sm90 MoE bind has something to rebind."""
    return reference_table()["moe.expert_mlp"]


def _with_combine(table: OpTable, impl_id: str) -> OpTable:
    entries = {op: table[op] for op in table.op_ids()}
    base = entries[P.COMBINE]
    entries[P.COMBINE] = OpBinding(base.fn, impl_id, owns=dict(base.owns), pins=dict(base.pins))
    return OpTable(entries)


def test_the_class_is_read_off_the_registry_and_is_not_empty():
    """Membership is a DECLARATION, not a list in ``runtimes/``: an impl joins by saying so in its
    family's ``spec.py``. An empty class refuses outright rather than admitting everything."""
    members = P.combine_twin_members()
    assert "pik_leaf_tree" in members, sorted(members)
    from isoexec.core.registry_build import build_registry

    declared = build_registry().get_op(P.COMBINE).impls
    assert members == {impl_id for impl_id, spec in declared.items() if spec.twin_class == P.COMBINE_TWIN_CLASS}


def test_the_shipped_trainer_combine_is_a_member_so_expert_parallelism_is_admitted():
    facts = incumbent_shard.validate_placement(_placement(), _table())
    assert facts["ep"] == 4 and facts["etp"] == 1


def test_a_non_member_impl_refuses_and_the_message_names_the_class():
    """The refusal this gate exists for. ``ref.k_order_combine`` is ``ops/reference.py``'s
    plain-torch combine: no ``spec.py`` declares it, so it is a class of ONE and nothing has proved
    it equal to the kernel whose name it echoes. At ``ep=1`` it is a perfectly good reference; at
    ``ep>1`` admitting it would be a bitwise claim nobody made."""
    impl = reference_table()[P.COMBINE].impl_id
    assert impl == "ref.k_order_combine" and impl not in P.combine_twin_members()
    with pytest.raises(P.ShardError) as exc:
        incumbent_shard.validate_placement(_placement(), _with_combine(_table(), impl))
    message = str(exc.value)
    assert f"moe.combine is bound to {impl!r}" in message
    assert P.COMBINE_TWIN_CLASS in message
    assert "ascending GLOBAL" in message and "fp32 accumulator" in message


def test_an_invented_impl_refuses_too_and_ep1_admits_every_one_of_them():
    """The gate is about EP invariance and nothing else, so it judges only where EP is on.

    This is the half the dead pin comparison also got right, and the half a membership check could
    plausibly have got wrong by refusing the reference composition everywhere.
    """
    broken = _with_combine(_table(), "float_sum_in_arrival_order")
    with pytest.raises(P.ShardError, match="is not a member of twin class"):
        incumbent_shard.validate_placement(_placement(), broken)
    one = Axis(1, 0, None)
    ep1 = Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)
    assert incumbent_shard.validate_placement(ep1, broken)["ep"] == 1


def test_the_gate_is_reachable_which_its_predecessor_was_not():
    """The regression this file is really for.

    The pins the old check read -- ``order`` and ``accum`` -- are written by no host and declared by
    no impl, so the comparison always compared a default against itself. Asserting their absence
    beside a refusal that DOES fire is what makes "this gate is live" a test rather than a claim.
    """
    table = _table()
    assert set(table[P.COMBINE].pins) & {"order", "accum"} == set(), "the pins the dead check read"
    incumbent_shard.validate_placement(_placement(), table)  # the shipped table passes
    with pytest.raises(P.ShardError, match="is not a member of twin class"):
        incumbent_shard.validate_placement(_placement(), _with_combine(table, "pik_leaf_tree_but_renamed"))


def test_the_only_arch_dependence_is_the_norm_recipe_and_it_is_not_the_combine(monkeypatch):
    """The other half of the folder pin: what ``sm90`` actually changes, stated rather than hidden.

    Two claims, because either alone would let the pin drift into a silencer. First, at the live
    arch of this node the shipped table refuses for the NORM recipe -- ``norms_sm90`` has no forward
    for the synthetic fixture's 32-wide GDN value head -- which is the reason the fixture above
    exists and has nothing to do with expert parallelism. Second, the combine binding the gate reads
    is the eager host's own on that arch too: no ``sm90`` package rebinds ``moe.combine``, so the
    pin removes the norm refusal and changes no input to the gate.
    """
    from isoexec.ops import _dispatch

    # Taken under the folder pin, i.e. the binding every other test here judges.
    pinned_combine = _table()[P.COMBINE]

    monkeypatch.setattr(_dispatch, "ARCH", ACCELERATOR)
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    with pytest.raises(ValueError, match=r"norms_sm90 .* no forward for widths \[32\]"):
        trainer_op_table(tiny_configs()["tiny_moe"])

    # The combine is not part of what the arch selects. ``moe`` is the one family whose op ids
    # include it, so its sm90 package is the one that could rebind it; it rebinds the expert region
    # and hands the combine back untouched. The entry the gate reads is therefore the eager host's
    # on both arches, and the pin above changes no input to the gate.
    cfg = tiny_configs()["tiny_moe"]
    entries = {P.COMBINE: pinned_combine, "moe.expert_mlp": _reference_expert_mlp()}
    from isoexec.tests.incumbent.op_adapters import bind_moe_sm90

    bind_moe_sm90(entries, cfg)
    assert entries["moe.expert_mlp"].impl_id != "ref.experts", "the sm90 bind did run"
    assert entries[P.COMBINE] is pinned_combine
    assert pinned_combine.impl_id == "pik_leaf_tree"
    assert pinned_combine.impl_id in P.combine_twin_members()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---- the EP wrapper's impl id: read off what was selected, never invented ------------------------


def test_the_ep_wrapper_keeps_the_impl_id_it_wrapped():
    """``make_ep_combine`` must not re-label its base.

    It used to stamp the literal ``"pik_leaf_tree_ep_owner_fold"`` -- the SM90 kernel's registered
    id -- whatever it wrapped, which is the false-equal the ``nn`` tier's Finding 1 was about: a
    host whose ``moe.combine`` is the plain-torch reference digests under the accelerator's id, and
    a CPU peer at EP=2 then reads byte-equal to an SM90 peer running different arithmetic. An impl
    id is READ OFF the selected package; "the wrapper moved bytes" is a fact about the placement
    and belongs in a pin.

    Written against a base that is NOT the SM90 id on purpose: under the old literal this case
    passed vacuously, because the stamp happened to equal what the base already said.
    """
    xp = P.expert_parallel(_placement(ep=2))
    base = OpBinding(lambda *a, **k: None, "ref.k_order_combine", pins={"accum": "fp32"})
    wrapped = incumbent_table.make_ep_combine(base, xp)
    assert wrapped.impl_id == "ref.k_order_combine"
    assert wrapped.impl_id != "pik_leaf_tree_ep_owner_fold"
    assert wrapped.pins["accum"] == "fp32", "the base's own pins must survive the wrap"
    assert wrapped.pins["ep"] == 2
    assert wrapped.pins["ep_movement"] == _EP_FOLD


def test_the_ep_movement_is_spelled_once_for_both_tiers():
    """The incumbent wrapper and ``nn/moe.py`` record the same movement under the same name.

    Two string literals for one fact is how two peers end up recording it differently, so the
    sharder imports the component tier's constant rather than repeating it.
    """
    from isoexec.nn.moe import EP_FOLD

    assert _EP_FOLD is EP_FOLD
    xp = P.expert_parallel(_placement(ep=2))
    wrapped = incumbent_table.make_ep_combine(OpBinding(lambda *a, **k: None, "pik_leaf_tree"), xp)
    assert wrapped.pins["ep_movement"] == EP_FOLD
