"""The op census this folder does NOT author, and the ops a dense hybrid actually reaches.

``isoexec/models/qwen3_5_9b/`` needs no census file either -- the incumbent's census is a fold over
the materialized layer table (``schema/kinds.py::census``). What this proves is that the fold can go
too: every op family that fold reaches has an OWNER in the composed model's slots, read off the
modules that will execute them, with nothing authored anywhere in this folder.

The difference between the two is the point. The fold answers "which ops would a config of this
shape reach"; the walk answers "which ops did the modules that are about to run actually resolve,
and to which implementation". Only the second can catch a row that resolved the wrong kernel, and
only the second survives the layer table's deletion.

WHAT THIS CHECKPOINT REACHES AND THE BASE MEMBER DOES NOT
=========================================================

A dense row runs ``mlp.act`` and owns no ``moe.*`` op at all, and it needs no sequence-parallel
gather/scatter pair, because those exist around a MIXTURE. So the same family ``Model``, at this
config, resolves a strictly smaller set than it does at the 35B-A3B's -- and the cases below assert
the difference in both directions rather than only that nothing is missing.
"""

from __future__ import annotations

from isoexec.models.qwen3_5_9b_experimental import Model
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
    assert "mlp.act" in reached and "attention.core.gqa" in reached and "gdn.core" in reached
    assert owned, "the composed model owns no ops; nothing resolved"
    missing = sorted(reached - set(owned))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"


def test_neither_the_census_nor_the_composition_reaches_a_mixture_op():
    """The dense delta, from both sides at once.

    The incumbent's fold over a dense layer table declares no ``moe.*`` family, and the composed
    model owns none -- so "this model runs no router" is agreement between the two mechanisms
    rather than a hole in one of them. A port that had built the mixture would own five ``moe.*``
    ops the census never mentions, and every other case in this file would still pass.
    """
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    owned = _owned(F.component(hf))
    reached = {decl.op_family for decl in census(incumbent_cfg)}
    assert not [op for op in owned if op.startswith("moe.")]
    assert not [op for op in reached if op.startswith("moe.")]
    assert "mlp.act" in owned


def test_the_ops_the_walk_adds_are_the_placement_seams():
    """The walk reports MORE than the census: the collectives, which the census cannot see.

    A fold over a layer table has no placement to fold over, so the movement a rank actually runs is
    exactly the part the incumbent census leaves out -- and it is the part that differs between a
    TP=1 trainer and a TP=8 engine. THREE here where the 35B-A3B adds five: the two sequence-
    parallel wires belong to the mixture this checkpoint does not have.
    """
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    extra = sorted(set(_owned(F.component(hf))) - {decl.op_family for decl in census(incumbent_cfg)})
    assert extra == ["collectives.all_gather", "collectives.cp_gather", "collectives.row_parallel",
                     "collectives.tp_copy"]


def test_a_trainer_at_tp1_leaves_no_slot_waiting_on_anything():
    """``verify_placed`` names every unfilled slot and the verb that fills it, and here there are
    none at all.

    That is a stronger statement than the 35B-A3B's, and it is the dense row's doing: the mixture's
    ``shared_row_parallel`` is the one entry that folder is left with, and a dense MLP's fc2 tree is
    the row's own ``row_parallel``, which resolves. Every gate this row has is bound before the
    forward; an unplaced component or a forgotten host stage would show up here as a verb.
    """
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert waiting == {}


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter.

    The component never sees the engine's KV cache or state pool, so the slot refuses until
    ``attach_core`` fills it -- and a GDN row's convolution waits on the same verb, because the
    attached core is the first thing that can say whether it absorbs the conv.
    """
    model = F.component(F.tiny_hf(), device="meta", side="engine")
    waiting = {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides
    assert waiting["lm.layers.0.mlp"] == []  # a dense MLP holds no state and waits for nothing


def test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything():
    """The MTP row is held, not executed -- so the three EXECUTION walks skip it whole.

    This checkpoint ships one MTP row exactly as the base member does, and the policy is the
    family's: the parameters are loadable, checkpointed and synced, and nothing executes them.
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
    read the subtree exactly as before -- its dense MLP included."""
    model = F.component(F.tiny_hf(), device="meta")
    held = [name for name in inventory(model) if name.startswith("mtp.")]
    assert held, "the MTP row holds tensors"
    assert "mtp.0.proj.weight" in held  # the fused-eh glue
    assert "mtp.0.layers.mixer.q" in held  # and the mirrored decoder row's own projections
    assert "mtp.0.layers.mlp.gate" in held  # which on this checkpoint is a DENSE mlp


def test_the_plain_hybrid_conventions_are_recorded_on_every_norm_the_model_resolved():
    """The convention is an INPUT of the resolution, not only a check that passed.

    Every gamma of this family is held ZERO-CENTERED, and every one of the model's norm sites
    records it -- which is what a peer reads. MiMo's same case records ``rms``; the two families
    are one component with a different constructor argument, and the record is where that shows.
    """
    ops = resolved_ops(F.component(F.tiny_hf()))
    norms = {site: slots["norm"] for site, slots in ops.items() if "norm" in slots}
    assert len(norms) == 2 * 4 + 1  # two per row, plus the final norm
    assert {r.inputs["convention"] for r in norms.values()} == {"rms_zero_centered"}
    assert {r.op for r in norms.values()} == {"norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"}


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """``provider="test"`` is what ``OpSlots`` stamps on a slot filled with a bare callable, so that
    a substituted op is visible in the identity report. A production trainer must have none."""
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
    # And the dense MLP's own three slots, resolved from the reference provider like every other.
    mlp = resolved_ops(model)["lm.layers.0.mlp"]
    assert set(mlp) == {"mm", "act", "row_parallel", "tp_copy"}
    assert mlp["act"].op == "mlp.act" and mlp["act"].inputs == {}
