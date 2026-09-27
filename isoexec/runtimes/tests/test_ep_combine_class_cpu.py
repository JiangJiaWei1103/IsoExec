"""Check expert-parallel admission against the registry's qualified combine twin class. Negative
controls ensure unsupported implementations are rejected.
"""

from __future__ import annotations

import pytest

from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.schema import Axis, Placement

#: A process-group handle sentinel. Nothing here runs a collective; ``ep>1`` only has to carry one.
GROUP = object()

#: The one spelling of the EP fold movement, which ``make_ep_combine`` records as a pin.
from isoexec.nn.moe import EP_FOLD as _EP_FOLD  # noqa: E402
from isoexec.tests.incumbent import shard as incumbent_shard
from isoexec.tests.incumbent import table as incumbent_table

#: The arch of the node these proofs run on, and the only one ``ops/_dispatch.FAMILIES`` has rows for.
ACCELERATOR = "sm90"


@pytest.fixture(autouse=True)
def _reference_norms(monkeypatch):
    """Pin reference norms so the tiny 32-wide fixture can build. A separate accelerator case
    verifies that the norm-width refusal is independent of the combine admission gate.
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
    """Membership is a declaration, not a list in ``runtimes/``: an impl joins by saying so in its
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
    plain-torch combine: no ``spec.py`` declares it, so it is a class of one and nothing has proved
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
    beside a refusal that does fire is what makes "this gate is live" a test rather than a claim.
    """
    table = _table()
    assert set(table[P.COMBINE].pins) & {"order", "accum"} == set(), "the pins the dead check read"
    incumbent_shard.validate_placement(_placement(), table)  # the shipped table passes
    with pytest.raises(P.ShardError, match="is not a member of twin class"):
        incumbent_shard.validate_placement(_placement(), _with_combine(table, "pik_leaf_tree_but_renamed"))


def test_the_only_arch_dependence_is_the_norm_recipe_and_it_is_not_the_combine(monkeypatch):
    """At SM90, verify the tiny norm width is unsupported while the combine binding used by the
    gate is unchanged.
    """
    from isoexec.ops import _dispatch

    # Taken under the folder pin, i.e. the binding every other test here judges.
    pinned_combine = _table()[P.COMBINE]

    monkeypatch.setattr(_dispatch, "ARCH", ACCELERATOR)
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    with pytest.raises(ValueError, match=r"norms_sm90 .* no forward for widths \[32\]"):
        trainer_op_table(tiny_configs()["tiny_moe"])

    # Architecture selection changes the expert kernel, not the combine binding under test.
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




def test_the_ep_wrapper_keeps_the_impl_id_it_wrapped():
    """Wrap a deliberately non-SM90 base and require its original identity, with EP movement
    recorded separately.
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
