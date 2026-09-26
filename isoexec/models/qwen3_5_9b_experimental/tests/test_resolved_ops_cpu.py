"""The op census this folder does NOT author, and the ops a dense hybrid actually reaches.

The driver and the shared cases are :mod:`isoexec.models.tests._ported_resolution`.

WHAT THIS CHECKPOINT REACHES AND THE BASE MEMBER DOES NOT
=========================================================

A dense row runs ``mlp.act`` and owns no ``moe.*`` op at all, and it needs no sequence-parallel
gather/scatter pair, because those exist around a MIXTURE. So the same family ``Model``, at this
config, resolves a strictly smaller set than it does at the 35B-A3B's -- and the cases below assert
the difference in both directions rather than only that nothing is missing.
"""

from __future__ import annotations

from isoexec.models.qwen3_5_9b_experimental import Model
from isoexec.models.tests._ported_resolution import (  # noqa: F401  (the cases this folder owes)
    assert_no_test_provider,
    engine_waiting,
    test_a_trainer_at_tp1_leaves_no_slot_waiting_on_anything,
    test_every_op_the_census_reaches_has_an_owner_in_the_composition,
    test_neither_the_census_nor_the_composition_reaches_a_mixture_op,
    test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything,
    test_the_mtp_tensors_are_still_loaded_sharded_and_synced,
    test_the_ops_the_walk_adds_are_the_placement_seams,
)
from isoexec.nn import resolved_ops

from . import _fixtures as F

FIXTURES = F
MODEL = Model

CENSUS_REACHES = ("mlp.act", "attention.core.gqa", "gdn.core")
CENSUS_ABSENT = ()

#: FOUR here where the 35B-A3B adds six: the two sequence-parallel wires belong to the mixture this
#: checkpoint does not have.
WALK_ADDS = (
    "collectives.all_gather",
    "collectives.cp_gather",
    "collectives.row_parallel",
    "collectives.tp_copy",
)

#: The fused-eh glue, the mirrored decoder row's own projections, and its MLP -- which on this
#: checkpoint is a DENSE one.
MTP_HELD = ("mtp.0.proj.weight", "mtp.0.layers.mixer.q", "mtp.0.layers.mlp.gate")


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter."""
    waiting = engine_waiting(F.component(F.tiny_hf(), device="meta", side="engine"))
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides
    assert waiting["lm.layers.0.mlp"] == []  # a dense MLP holds no state and waits for nothing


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
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
    assert head["lm_head_slice"].op == "logprobs.lm_head_slice"
    assert head["log_softmax"].op == "logprobs.log_softmax"
    # And the dense MLP's own three slots, resolved from the reference provider like every other.
    mlp = resolved_ops(model)["lm.layers.0.mlp"]
    assert set(mlp) == {"mm", "act", "row_parallel", "tp_copy"}
    assert mlp["act"].op == "mlp.act" and mlp["act"].inputs == {}
