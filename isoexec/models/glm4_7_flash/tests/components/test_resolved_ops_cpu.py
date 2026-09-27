"""CPU checks of resolved operation ownership and deferred engine slots for GLM-4.7-Flash.
Plain-gamma latent norms, interleaved rotary lanes and selection-only router bias are preserved.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

import pytest

from isoexec.models.glm4_7_flash import Model
from isoexec.models.glm4_7_flash.model import build_mixer
from isoexec.models.tests._ported_resolution import (  # noqa: F401  (the cases this folder owes)
    assert_absent,
    assert_no_test_provider,
    engine_waiting,
    owned,
    reached_by_census,
    test_every_op_the_census_reaches_has_an_owner_in_the_composition,
    test_the_ops_the_walk_adds_are_the_placement_seams,
)
from isoexec.nn import LatentAttention
from isoexec.nn import inventory, place, resolved_ops, verify_placed

from isoexec.models.glm4_7_flash.tests.components import _fixtures as F

FIXTURES = F
MODEL = Model

CENSUS_REACHES = ("attention.core.mla", "norms.mla", "mlp.act", "moe.route_mechanics")
#: Named in the case below instead, which asserts them against both mechanisms at once.
CENSUS_ABSENT = ()

#: four here: the mixture contributes the sequence-parallel pair, and there is no
#: ``collectives.all_gather`` because no GLM row splits a key/value head -- the latent stream is
#: replicated on every rank.
WALK_ADDS = (
    "collectives.row_parallel",
    "collectives.sp_gather",
    "collectives.sp_scatter",
    "collectives.tp_copy",
)


def test_the_ops_an_mla_row_does_not_reach_are_absent_from_both_sides():
    """The absences, from both mechanisms at once, so that each is agreement and not a hole."""
    hf = F.tiny_hf()
    assert_absent(
        owned(F.component(hf)),
        reached_by_census(F, hf),
        {"attention.core.gqa", "norms.qk", "attention.gate", "gdn.core", "collectives.all_gather"},
    )


def test_the_two_latent_norms_resolve_separately_at_their_own_widths():
    """Resolve query and KV latent norms at their own widths rather than sharing one width-specific
    binding.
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
    """Every plain-gamma norm must record rms as an input so peer comparison can detect convention
    differences.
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
    """Record checkpoint lane order in model facts while resolving the same rotate-half kernel."""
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
    """At TP=1, only configuration-absent or unnecessary mixture slots remain unfilled."""
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert {slot for slots in waiting.values() for slot in slots} == {"shared_row_parallel"}
    assert all(verb.startswith("nothing does:") for slots in waiting.values() for verb in slots.values())
    # The dense row has no mixture and therefore no such slot at all.
    assert "lm.layers.0.mlp" not in waiting


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """Every GLM row is an MLA row, so every row waits on exactly one core and on nothing else --
    there is no convolution state and no second cache-bearing stage anywhere in this model."""
    model = F.component(F.tiny_hf(), device="meta", side="engine")
    waiting = engine_waiting(model)
    assert waiting["lm.layers.0.mixer"] == waiting["lm.layers.1.mixer"] == ["core"]
    assert waiting["lm.layers.0"] == [] and waiting["lm.layers.0.mlp"] == []
    assert waiting["lm.head"] == []
    assert set(verify_placed(model)["lm.head"]) == {"lm_head_slice", "log_softmax"}


def test_the_latent_cache_this_row_declares_is_the_one_the_incumbent_declares():
    """The engine-side state, read off the component instead of folded out of a layer table."""
    from isoexec.schema import state_specs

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
    assert kv.shape == (512 + 64,)  # [c_kv | k_pe] as one entry, not a key and a value


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """All resolved stages must carry provider provenance rather than fixture-callable
    substitutions.
    """
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    mixer = resolved_ops(model)["lm.layers.0.mixer"]
    assert set(mixer) == {"mm", "q_latent_norm", "kv_latent_norm", "rope", "core", "row_parallel", "tp_copy"}
    assert {r.provider for r in mixer.values()} == {"ops.reference", "ops.collectives"}
    assert mixer["core"].op == "attention.core.mla"
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}


def test_the_mixer_is_a_component_and_the_walk_places_it_like_any_other():
    """The ordinary placement walk reaches the MLA mixer and records its own site."""
    from isoexec.nn import Component

    model = Model(F.configs(F.tiny_hf())[0], device="meta")
    mixer = model.lm.layers[0].mixer
    assert isinstance(mixer, LatentAttention) and isinstance(mixer, Component)
    assert mixer.site is None and not mixer.placed
    placed = place(model, F.placement(), op_table=OpTable(mode="reference"))
    assert "lm.layers.0.mixer" in placed and mixer.site == "lm.layers.0.mixer"
    assert set(mixer.tensor_axes()) == set(dict(mixer.named_parameters()))
    assert set(inventory(model)) >= {f"lm.layers.0.mixer.{role}" for role in mixer.tensor_axes()}
    assert "lm.layers.0.mixer" in resolved_ops(model)


def test_the_mixer_narrows_its_head_count_at_tp_and_refuses_a_fractional_shard():
    """MLA up projections use heads // TP; reject layouts that cannot assign whole heads."""
    from isoexec.nn.component import PlacementError

    cfg = F.configs(F.tiny_hf())[0]
    # Place only the MLA subtree: the reference shared expert lacks a TP row_parallel seam.
    mixer = build_mixer(cfg, device="meta")
    place(mixer, F.placement(tp=2), prefix="lm.layers.0.mixer", op_table=OpTable(mode="reference"))
    assert mixer.heads_local == 1 and mixer.heads == 2  # the global count is untouched
    assert mixer.site == "lm.layers.0.mixer"

    fractional = build_mixer(cfg, device="meta")
    with pytest.raises(PlacementError, match="do not divide tp=4"):
        place(fractional, F.placement(tp=4), prefix="lm.layers.0.mixer", op_table=OpTable(mode="reference"))


def test_sequence_parallelism_is_refused_by_name_rather_than_approximated():
    """Reject SP because the latent TP wire would gather tokens after local head geometry was
    chosen.
    """
    import dataclasses

    from isoexec.nn.component import PlacementError

    mixer = build_mixer(F.configs(F.tiny_hf())[0], device="meta")
    sp = dataclasses.replace(F.placement(tp=2), sp=True)
    with pytest.raises(PlacementError, match="no sequence-parallel form"):
        place(mixer, sp, prefix="lm.layers.0.mixer", op_table=OpTable(mode="reference"))
