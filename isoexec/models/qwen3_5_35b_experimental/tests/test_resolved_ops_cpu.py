"""The op census this folder does NOT author.

``isoexec/models/qwen3_5_35b_a3b/`` needs no census file either -- the incumbent's census is a fold
over the materialized layer table (``schema/kinds.py::census``). What this proves is that the fold
can go too: every op family that fold reaches has an OWNER in the composed model's slots, read off
the modules that will execute them, with nothing authored anywhere in this folder.

The difference between the two is the point. The fold answers "which ops would a config of this
shape reach"; the walk answers "which ops did the modules that are about to run actually resolve,
and to which implementation". Only the second can catch a row that resolved the wrong kernel, and
only the second survives the layer table's deletion.
"""

from __future__ import annotations

from isoexec.models.qwen3_5_35b_experimental import Model
from isoexec.nn import inventory, place, resolved_ops, verify_placed
from isoexec.schema.kinds import census

from . import _fixtures as F


def _owned(model) -> dict[str, set[str]]:
    """``{op id: {impl ids}}`` over every slot of every placed component.

    ``ResolvedOp.ops`` is the whole statement: a composed or fused stage lists every op id whose
    bits it computes, so the GDN core's in-kernel l2 norm and gating appear here under the core's
    impl exactly as they appear in the census as ops of their own.
    """
    out: dict[str, set[str]] = {}
    for slots in resolved_ops(model).values():
        for resolved in slots.values():
            for op in resolved.ops:
                out.setdefault(op, set()).add(resolved.impl)
    return out


def test_every_op_the_census_reaches_has_an_owner_in_the_composition():
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    owned = _owned(F.component(hf))
    reached = {decl.op_family for decl in census(incumbent_cfg)}
    # Guard the guard: a census that reached nothing would make the line below vacuous, and so would
    # a composition that owned nothing -- ``missing`` is a DIFFERENCE, and an empty left operand is
    # empty for the wrong reason.
    assert {"moe.expert_mlp", "attention.core.gqa", "gdn.core", "moe.combine"} <= reached
    assert owned, "the composed model owns no ops; nothing resolved"
    missing = sorted(reached - set(owned))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"


def test_the_ops_the_walk_adds_are_the_placement_seams():
    """The walk reports MORE than the census: the collectives, which the census cannot see.

    A fold over a layer table has no placement to fold over, so the movement a rank actually runs is
    exactly the part the incumbent census leaves out -- and it is the part that differs between a
    TP=1 trainer and a TP=8 engine.
    """
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    extra = sorted(set(_owned(F.component(hf))) - {decl.op_family for decl in census(incumbent_cfg)})
    assert extra == [
        "collectives.all_gather",
        "collectives.cp_gather",
        "collectives.row_parallel",
        "collectives.sp_gather",
        "collectives.sp_scatter",
        "collectives.tp_copy",
    ]


def test_a_trainer_at_tp1_leaves_nothing_waiting_but_the_seams_it_does_not_need():
    """``verify_placed`` names every unfilled slot and the verb that fills it.

    At TP=1 on a trainer the only entries are statements that nothing fills them -- an unplaced
    component or a forgotten host stage would show up here as a verb instead, before the forward.
    """
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert {slot for slots in waiting.values() for slot in slots} == {"shared_row_parallel"}
    assert all(verb.startswith("nothing does:") for slots in waiting.values() for verb in slots.values())


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter.

    The component never sees the engine's KV cache or state pool, so the slot refuses until
    ``attach_core`` fills it -- and a GDN row's convolution waits on the same verb, because the
    attached core is the first thing that can say whether it absorbs the conv.
    """
    model = Model(F.configs(F.tiny_hf())[0], device="meta")
    place(model, F.placement(side="engine"))
    waiting = {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides


def test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything():
    """The MTP row is held, not executed -- so the three EXECUTION walks skip it whole.

    It is built from the same components a decoder row is built from, so nothing about its shape
    says it does not run; ``_MtpRow.unexecuted_subtree()`` says it. Placing it would resolve kernels
    nobody calls, and on an engine -- whose adapter binds ``lm.layers`` and nothing else -- it would
    leave cores waiting forever on an ``attach_core`` that never comes, which a peer comparison
    reads as a per-site difference at a site that computes nothing on either host.
    """
    hf = F.tiny_hf()
    for side in ("trainer", "engine"):
        model = Model(F.configs(hf)[0], device="meta")
        placed = place(model, F.placement(side=side))
        assert [site for site in placed if site.startswith("mtp")] == [], side
        assert [site for site in resolved_ops(model) if site.startswith("mtp")] == [], side
        assert [site for site in verify_placed(model) if site.startswith("mtp")] == [], side


def test_the_mtp_tensors_are_still_loaded_sharded_and_synced():
    """The other half of the statement, and the reason the skip is not a deletion: the WEIGHT walks
    read the subtree exactly as before. A checkpoint that lost these rows would be a different
    checkpoint (PROOF 1 compares every one of them against the incumbent vocabulary)."""
    model = Model(F.configs(F.tiny_hf())[0], device="meta")
    place(model, F.placement())
    held = [name for name in inventory(model) if name.startswith("mtp.")]
    assert held, "the MTP row holds tensors"
    assert "mtp.0.proj.weight" in held  # the fused-eh glue
    assert "mtp.0.layers.mixer.q" in held  # and the mirrored decoder row's own projections


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """``provider="test"`` is what ``OpSlots`` stamps on a slot filled with a bare callable, so that
    a substituted op is visible in the identity report. A production trainer must have none.

    The head is the case that used to fail it: its row selection and log-softmax were left unbound
    for "the adapter" on both sides, and a trainer has nothing to put there but bare callables. On a
    trainer both are a function of the side and of ``Placement.tp.group`` alone, so ``LMHead._place``
    resolves them and this fixture installs nothing at all.
    """
    model = F.component(F.tiny_hf())
    substituted = {
        f"{site}.{slot}": resolved.impl
        for site, slots in resolved_ops(model).items()
        for slot, resolved in slots.items()
        if resolved.provider == "test"
    }
    assert substituted == {}
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
    assert head["lm_head_slice"].op == "logprobs.lm_head_slice"
    assert head["log_softmax"].op == "logprobs.log_softmax"
