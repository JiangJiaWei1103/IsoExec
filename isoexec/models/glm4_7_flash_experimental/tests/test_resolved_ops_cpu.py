"""The op census this folder does NOT author, and what an MLA row resolves.

``isoexec/models/glm4_7_flash/`` needs no census file either -- the incumbent's census is a fold over
the materialized layer table (``schema/kinds.py::census``). What this proves is that the fold can go
too: every op family that fold reaches has an OWNER in the composed model's slots, read off the
modules that will execute them, with nothing authored anywhere in this folder.

The difference between the two is the point. The fold answers "which ops would a config of this
shape reach"; the walk answers "which ops did the modules that are about to run actually resolve,
and to which implementation". Only the second can catch a row that resolved the wrong kernel, and
only the second survives the layer table's deletion.

WHAT AN MLA ROW OWNS THAT A GQA ROW DOES NOT
============================================

``attention.core.mla`` rather than ``attention.core.gqa``, and ``norms.mla`` for the two latent
norms -- twice, under one op id, because the two normalize different widths and ``norms.mla``
SELECTS on the width. And what it does NOT own: no ``norms.qk`` (an MLA row has no per-head q/k
gamma), no ``attention.gate``, and no ``collectives.all_gather`` (the latent stream is replicated,
so there is no fraction of a head to reassemble). Each of those absences is asserted, because "the
census reaches nothing this composition is missing" would be satisfied by a composition that owned
far too much.
"""

from __future__ import annotations

import pytest

from isoexec.models.glm4_7_flash_experimental import Model
from isoexec.models.glm4_7_flash_experimental.model import build_mixer
from isoexec.models.glm4_7_flash_experimental.mla import LatentAttention
from isoexec.nn import inventory, place, resolved_ops, verify_placed
from isoexec.schema.kinds import census

from . import _fixtures as F


def _owned(model) -> dict[str, set[str]]:
    """``{op id: {impl ids}}`` over every slot of every placed component.

    ``ResolvedOp.ops`` is the whole statement: a composed or fused stage lists every op id whose
    bits it computes, so a fused kernel's owned ids appear here under that kernel's impl exactly as
    they appear in the census as ops of their own.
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
    missing = sorted(reached - set(owned))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"
    # Guard the guard: a census that reached nothing would make the line above vacuous.
    assert {"attention.core.mla", "norms.mla", "mlp.act", "moe.route_mechanics"} <= reached


def test_the_ops_an_mla_row_does_not_reach_are_absent_from_both_sides():
    """The absences, from both mechanisms at once, so that each is agreement and not a hole."""
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    owned = _owned(F.component(hf))
    reached = {decl.op_family for decl in census(incumbent_cfg)}
    absent = {"attention.core.gqa", "norms.qk", "attention.gate", "gdn.core", "collectives.all_gather"}
    assert absent.isdisjoint(owned)
    assert absent.isdisjoint(reached)


def test_the_ops_the_walk_adds_are_the_placement_seams():
    """The walk reports MORE than the census: the collectives, which the census cannot see.

    A fold over a layer table has no placement to fold over, so the movement a rank actually runs is
    exactly the part the incumbent census leaves out. FOUR here: the mixture contributes the
    sequence-parallel pair, and there is no ``collectives.all_gather`` because no GLM row splits a
    key/value head -- the latent stream is replicated on every rank.
    """
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    extra = sorted(set(_owned(F.component(hf))) - {decl.op_family for decl in census(incumbent_cfg)})
    assert extra == [
        "collectives.row_parallel",
        "collectives.sp_gather",
        "collectives.sp_scatter",
        "collectives.tp_copy",
    ]


def test_the_two_latent_norms_resolve_separately_at_their_own_widths():
    """The one slot-set decision this component makes that ``isoexec.nn.Attention`` does not.

    ``norms.mla`` selects on the normalized WIDTH, and an MLA row normalizes two different ones --
    the query rank and the kv rank. A single slot would be checked against one of them and, on an
    arch that serves exactly one, would bind a kernel with no forward for the other. So there are
    two slots under one op id, and the record shows both.
    """
    model = F.component(F.tiny_hf())
    mixer = model.lm.layers[0].mixer
    slots = resolved_ops(model)["lm.layers.0.mixer"]
    assert {"q_latent_norm", "kv_latent_norm"} <= set(slots)
    assert slots["q_latent_norm"].op == slots["kv_latent_norm"].op == "norms.mla"
    # The two ranks really are different on this checkpoint, so the split is not decorative.
    assert mixer.q_lora_rank != mixer.kv_lora_rank
    # Both record the convention the component holds its gammas in; a peer reads exactly this.
    assert {r.inputs["convention"] for r in (slots["q_latent_norm"], slots["kv_latent_norm"])} == {"rms"}
    assert {r.inputs["eps"] for r in (slots["q_latent_norm"], slots["kv_latent_norm"])} == {mixer.eps}


def test_the_plain_gamma_convention_is_recorded_on_every_norm_the_model_resolved():
    """The convention is an INPUT of the resolution, not only a check that passed.

    Two peers that each hold a self-consistent gamma under DIFFERENT conventions each pass their own
    local check and disagree by a factor the weights do not carry, so the value has to reach the
    record a peer reads. Every norm site of this model records ``rms`` -- the five decoder gammas
    and the four latent ones alike.
    """
    ops = resolved_ops(F.component(F.tiny_hf()))
    rms = {site: slots["norm"] for site, slots in ops.items() if "norm" in slots}
    assert len(rms) == 2 * 2 + 1  # two per row, plus the final norm
    assert {r.inputs["convention"] for r in rms.values()} == {"rms"}
    assert {r.impl for r in rms.values()} == {"ref.rms"}
    latent = [
        slots[slot]
        for slots in ops.values()
        for slot in ("q_latent_norm", "kv_latent_norm")
        if slot in slots
    ]
    assert len(latent) == 4  # two per row
    assert {r.inputs["convention"] for r in latent} == {"rms"}


def test_the_rotary_lane_order_is_model_identity_and_not_a_resolution_selector():
    """Where the lane order lives, and why it is not among the rope resolution's facts.

    The gather that turns adjacent ``(real, imag)`` pairs into rotate-half coordinates runs BEFORE
    the rotation, so what ``rope.apply`` is asked for is rotate-half whatever the checkpoint stores
    -- which is also why the attention family's resolver accepts ``style`` and would refuse an
    unknown selector. The lane order reaches model identity through the component's ``facts()``,
    the record the config hash reads, exactly as the incumbent carries it on ``schema.MLA``.
    """
    model = F.component(F.tiny_hf())
    mixer = model.lm.layers[0].mixer
    rope = resolved_ops(model)["lm.layers.0.mixer"]["rope"]
    assert rope.op == "rope.apply"
    assert rope.inputs == {"style": "neox", "rotary_dim": mixer.qk_rope_head_dim, "theta": mixer.rope_theta}
    assert mixer.facts()["rope_style"] == "interleaved"
    assert mixer.facts()["kind"] == "mla"
    # Every constructor value that changes the numbers is in the record; the widths, the ranks, the
    # convention and the eps included. Nothing cross-checks this mapping, which is why it is listed.
    assert set(mixer.facts()) == {
        "kind", "hidden", "heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
        "v_head_dim", "head_dim", "rope_theta", "rope_style", "norm_convention", "eps", "held_dtype",
    }


def test_a_trainer_at_tp1_leaves_only_the_mixture_seam_it_does_not_need():
    """``verify_placed`` names every unfilled slot and the verb that fills it.

    At TP=1 on a trainer the only entry is a statement that nothing fills it -- the shared expert's
    fc2 tree, which its own kernel owns at this degree. An unplaced component or a forgotten host
    stage would show up here as a verb instead, before the forward.
    """
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert {slot for slots in waiting.values() for slot in slots} == {"shared_row_parallel"}
    assert all(verb.startswith("nothing does:") for slots in waiting.values() for verb in slots.values())
    # The DENSE row has no mixture and therefore no such slot at all.
    assert "lm.layers.0.mlp" not in waiting


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter.

    The component never sees the engine's latent cache, so the slot refuses until ``attach_core``
    fills it. Every GLM row is an MLA row, so every row waits on exactly ONE core and on nothing
    else -- there is no convolution state and no second cache-bearing stage anywhere in this model.
    """
    model = F.component(F.tiny_hf(), device="meta", side="engine")
    waiting = {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }
    assert waiting["lm.layers.0.mixer"] == waiting["lm.layers.1.mixer"] == ["core"]
    assert waiting["lm.layers.0"] == [] and waiting["lm.layers.0.mlp"] == []
    assert waiting["lm.head"] == []
    assert set(verify_placed(model)["lm.head"]) == {"lm_head_slice", "log_softmax"}


def test_the_latent_cache_this_row_declares_is_the_one_the_incumbent_declares():
    """The engine-side state, read off the component instead of folded out of a layer table."""
    from isoexec.common.state import state_specs

    cfg, incumbent_cfg = F.configs(F.real_hf())
    model = Model(cfg)
    want = state_specs(incumbent_cfg)
    got = {
        f"lm.layers.{i}": tuple(block.mixer.state_specs()) for i, block in enumerate(model.lm.layers)
    }
    assert set(got) == set(want)
    assert got == want
    (kv,) = got["lm.layers.0"]
    assert (kv.name, kv.granularity, kv.dtype) == ("kv_latent", "per_token", "bf16")
    assert kv.shape == (512 + 64,)  # [c_kv | k_pe] as ONE entry, not a key and a value


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """``provider="test"`` is what ``OpSlots`` stamps on a slot filled with a bare callable, so that
    a substituted op is visible in the identity report. A production trainer must have none.

    It matters more here than in the other ported folders: the mixer is a component this tier does
    not ship, so if anything in this port were going to reach for a bare callable it would be that
    module. Every slot it holds is a ``ResolvedOp`` the tier's own resolver built.
    """
    model = F.component(F.tiny_hf())
    substituted = {
        f"{site}.{slot}": resolved.impl
        for site, slots in resolved_ops(model).items()
        for slot, resolved in slots.items()
        if resolved.provider == "test"
    }
    assert substituted == {}
    mixer = resolved_ops(model)["lm.layers.0.mixer"]
    assert set(mixer) == {"mm", "q_latent_norm", "kv_latent_norm", "rope", "core", "row_parallel", "tp_copy"}
    assert {r.provider for r in mixer.values()} == {"ops.reference", "ops.collectives"}
    assert mixer["core"].op == "attention.core.mla"
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}


def test_the_mixer_is_a_component_and_the_walk_places_it_like_any_other():
    """The out-of-tier component, checked against the tier's own contract rather than described.

    ``place`` calls ``apply_placement`` on anything that IS a ``Component``; ``inventory`` refuses a
    module that holds parameters and declares no ``tensor_axes``; ``resolved_ops`` refuses one that
    was never placed. This asserts the mixer passes all three -- which is what "written to the tier's
    component contract" means, and what makes moving the file to ``isoexec/nn/mla.py`` a move.
    """
    from isoexec.nn import Component

    model = Model(F.configs(F.tiny_hf())[0], device="meta")
    mixer = model.lm.layers[0].mixer
    assert isinstance(mixer, LatentAttention) and isinstance(mixer, Component)
    assert mixer.site is None and not mixer.placed
    placed = place(model, F.placement())
    assert "lm.layers.0.mixer" in placed and mixer.site == "lm.layers.0.mixer"
    assert set(mixer.tensor_axes()) == set(dict(mixer.named_parameters()))
    assert set(inventory(model)) >= {f"lm.layers.0.mixer.{role}" for role in mixer.tensor_axes()}
    assert "lm.layers.0.mixer" in resolved_ops(model)


def test_the_mixer_narrows_its_head_count_at_tp_and_refuses_a_fractional_shard():
    """The activation geometry this component owns, and the one placement it will not take.

    ``q_up`` and ``kv_up`` split by WHOLE query heads, so at ``tp`` this rank's up projections
    produce ``heads // tp`` of them and the per-head views must say so -- which is why the local
    count is derived here and not in the sharder, exactly as ``isoexec/nn/attention.py`` argues for
    its own kv granule. A ``tp`` that does not divide the head count has no absorbed core at all, so
    it refuses by name rather than producing a view error three stages later.

    Note what is NOT here: a below-granule policy. The latent key/value stream is replicated, so no
    rank ever holds a fraction of a head and there is nothing to gather back together.
    """
    from isoexec.nn.component import PlacementError

    cfg = F.configs(F.tiny_hf())[0]
    # The MIXER subtree alone, at its own FQN. The whole model does not place at tp>1 on the
    # reference arm -- ``ops/reference.py``'s shared-expert binding exposes no ``row_parallel``
    # seam, which ``isoexec/nn/_seams.bind_seam`` refuses by name -- and that is the mixture's
    # limitation, not this row's. Placing the subtree keeps the case about the thing it names.
    mixer = build_mixer(cfg, device="meta")
    place(mixer, F.placement(tp=2), prefix="lm.layers.0.mixer")
    assert mixer.heads_local == 1 and mixer.heads == 2  # the GLOBAL count is untouched
    assert mixer.site == "lm.layers.0.mixer"

    fractional = build_mixer(cfg, device="meta")
    with pytest.raises(PlacementError, match="do not divide tp=4"):
        place(fractional, F.placement(tp=4), prefix="lm.layers.0.mixer")


def test_sequence_parallelism_is_refused_by_name_rather_than_approximated():
    """This row's column-parallel wire sits after the replicated down projections, so an SP gather
    there would not match the token count its head views are built from. The refusal says so at
    placement; the alternative is a shape error mid-forward, or a rearranged batch."""
    import dataclasses

    from isoexec.nn.component import PlacementError

    mixer = build_mixer(F.configs(F.tiny_hf())[0], device="meta")
    sp = dataclasses.replace(F.placement(tp=2), sp=True)
    with pytest.raises(PlacementError, match="no sequence-parallel form"):
        place(mixer, sp, prefix="lm.layers.0.mixer")
