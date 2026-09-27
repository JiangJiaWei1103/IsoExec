"""PROOF 5 (L0, CPU): the op census a ported folder does NOT author -- the driver, shared by five.

The incumbent's census is a fold over the materialized layer table
(``schema/kinds.py::census``). What these proofs show is that the fold can go too: every op family
that fold reaches has an OWNER in the composed model's slots, read off the modules that will
execute them, with nothing authored in any model folder.

The difference between the two mechanisms is the point. The fold answers "which ops would a config
of this shape reach"; the walk answers "which ops did the modules that are about to run actually
resolve, and to which implementation". Only the second can catch a row that resolved the wrong
kernel, and only the second survives the layer table's deletion.

A folder supplies these module-level names and imports the cases it owes:

``FIXTURES`` / ``MODEL``
    Its ``_fixtures`` module and its ``Model`` class.
``CENSUS_REACHES``
    Op ids the census must reach. It guards the guard: a census that reached nothing would make
    the "nothing is missing" difference vacuous, and an empty left operand is empty for the wrong
    reason.
``CENSUS_ABSENT``
    Op ids that must be missing from BOTH mechanisms, so each absence is agreement rather than a
    hole in one of them.
``WALK_ADDS``
    The collectives the walk reports and the census cannot see -- the movement a rank actually
    runs, which is the part that differs between a TP=1 trainer and a TP=8 engine.
``MTP_HELD``
    Tensor names under the held-and-unexecuted MTP row, for the folders that ship one.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

from isoexec.nn import inventory, place, resolved_ops, verify_placed
from isoexec.schema.kinds import census


def owned(model) -> dict[str, set[str]]:
    """``{op id: {impl ids}}`` over every slot of every placed component.

    ``BoundOp.ops`` is the whole statement: a composed or fused stage lists every op id whose
    bits it computes, so the GDN core's in-kernel l2 norm and gating appear here under the core's
    impl exactly as they appear in the census as ops of their own.
    """
    out: dict[str, set[str]] = {}
    for slots in resolved_ops(model).values():
        for resolved in slots.values():
            for op in resolved.ops:
                out.setdefault(op, set()).add(resolved.impl)
    return out


def reached_by_census(fixtures, hf) -> set[str]:
    """The op families the incumbent's fold over the layer table declares for ``hf``."""
    _, incumbent_cfg = fixtures.configs(hf)
    return {decl.op_family for decl in census(incumbent_cfg)}


def assert_absent(owned_ops, reached, names) -> None:
    """``names`` reach neither mechanism, so each absence is agreement and not a hole."""
    assert set(names).isdisjoint(owned_ops), sorted(set(names) & set(owned_ops))
    assert set(names).isdisjoint(reached), sorted(set(names) & set(reached))


def engine_waiting(model) -> dict[str, list[str]]:
    """Per site, the slots still waiting on ``attach_core``.

    The component never sees the engine's KV cache, latent cache or state pool, so those slots
    refuse until the adapter fills them -- and a GDN row's convolution waits on the same verb,
    because the attached core is the first thing that can say whether it absorbs the conv.
    """
    return {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }


def assert_no_test_provider(model) -> None:
    """``provider="test"`` is what ``OpSlots`` stamps on a slot filled with a bare callable, so
    that a substituted op is visible in the identity report. A production trainer must have none.

    Nothing in these folders can make one appear: there is no fixture table and no redirect of
    ``isoexec.nn``'s internals, so every slot of a placed model holds a ``BoundOp`` the tier's
    own resolver built, with a real impl id from ``ops/reference.py``. A fixture that injected
    callables instead would show up here.
    """
    substituted = {
        f"{site}.{slot}": resolved.impl
        for site, slots in resolved_ops(model).items()
        for slot, resolved in slots.items()
        if resolved.provider == "test"
    }
    assert substituted == {}


def test_every_op_the_census_reaches_has_an_owner_in_the_composition(request):
    module = request.module
    f = module.FIXTURES
    hf = f.tiny_hf()
    owned_ops = owned(f.component(hf))
    reached = reached_by_census(f, hf)
    assert set(module.CENSUS_REACHES) <= reached, sorted(set(module.CENSUS_REACHES) - reached)
    assert owned_ops, "the composed model owns no ops; nothing resolved"
    missing = sorted(reached - set(owned_ops))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"
    assert_absent(owned_ops, reached, module.CENSUS_ABSENT)


def test_the_ops_the_walk_adds_are_the_placement_seams(request):
    """The walk reports MORE than the census: the collectives, which the census cannot see.

    A fold over a layer table has no placement to fold over, so the movement a rank actually runs
    is exactly the part the incumbent census leaves out.
    """
    f = request.module.FIXTURES
    hf = f.tiny_hf()
    extra = sorted(set(owned(f.component(hf))) - reached_by_census(f, hf))
    assert extra == list(request.module.WALK_ADDS)


def test_neither_the_census_nor_the_composition_reaches_a_mixture_op(request):
    """The dense delta, from both sides at once.

    The incumbent's fold over a dense layer table declares no ``moe.*`` family, and the composed
    model owns none -- so "this model runs no router" is agreement between the two mechanisms
    rather than a hole in one of them. A port that had built the mixture would own five ``moe.*``
    ops the census never mentions, and every other case in this file would still pass.
    """
    f = request.module.FIXTURES
    hf = f.tiny_hf()
    owned_ops = owned(f.component(hf))
    reached = reached_by_census(f, hf)
    assert not [op for op in owned_ops if op.startswith("moe.")]
    assert not [op for op in reached if op.startswith("moe.")]
    assert "mlp.act" in owned_ops


def test_a_trainer_at_tp1_leaves_no_slot_waiting_on_anything(request):
    """``verify_placed`` names every unfilled slot and the verb that fills it, and for a dense
    member there are none at all.

    That is a stronger statement than the mixture folders', and it is the dense row's doing: a
    dense MLP's fc2 tree is the row's own ``row_parallel``, which resolves, where a mixture is left
    with its ``shared_row_parallel``. Every gate this row has is bound before the forward; an
    unplaced component or a forgotten host stage would show up here as a verb.
    """
    f = request.module.FIXTURES
    assert {site: slots for site, slots in verify_placed(f.component(f.tiny_hf())).items() if slots} == {}


def test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything(request):
    """The MTP row is held, not executed -- so the three EXECUTION walks skip it whole.

    It is built from the same components a decoder row is built from, so nothing about its shape
    says it does not run; ``_MtpRow.unexecuted_subtree()`` says it. Placing it would resolve
    kernels nobody calls, and on an engine -- whose adapter binds ``lm.layers`` and nothing else --
    it would leave cores waiting forever on an ``attach_core`` that never comes, which a peer
    comparison reads as a per-site difference at a site that computes nothing on either host.
    """
    f = request.module.FIXTURES
    hf = f.tiny_hf()
    for side in ("trainer", "engine"):
        model = request.module.MODEL(f.configs(hf)[0], device="meta")
        placed = place(model, f.placement(side=side), op_table=OpTable(mode="reference"))
        assert [site for site in placed if site.startswith("mtp")] == [], side
        assert [site for site in resolved_ops(model) if site.startswith("mtp")] == [], side
        assert [site for site in verify_placed(model) if site.startswith("mtp")] == [], side


def test_the_mtp_tensors_are_still_loaded_sharded_and_synced(request):
    """The other half of the statement, and the reason the skip is not a deletion: the WEIGHT
    walks read the subtree exactly as before. A checkpoint that lost these rows would be a
    different checkpoint (PROOF 1 compares every one of them against the incumbent vocabulary).
    """
    f = request.module.FIXTURES
    held = [name for name in inventory(f.component(f.tiny_hf(), device="meta")) if name.startswith("mtp.")]
    assert held, "the MTP row holds tensors"
    missing = [name for name in request.module.MTP_HELD if name not in held]
    assert missing == [], missing
