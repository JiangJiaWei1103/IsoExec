"""CPU checks of resolved operation ownership and deferred engine slots for Qwen3.5-35B-A3B. The
hybrid mixer order, routed auxiliary scores and held MTP tensors are covered.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.tests._ported_resolution import (  # noqa: F401  (the cases this folder owes)
    assert_no_test_provider,
    engine_waiting,
    test_every_op_the_census_reaches_has_an_owner_in_the_composition,
    test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything,
    test_the_mtp_tensors_are_still_loaded_sharded_and_synced,
    test_the_ops_the_walk_adds_are_the_placement_seams,
)
from isoexec.nn import place, resolved_ops, verify_placed

from isoexec.models.qwen3_5_35b_a3b.tests.components import _fixtures as F

FIXTURES = F
MODEL = Model

CENSUS_REACHES = ("moe.expert_mlp", "attention.core.gqa", "gdn.core", "moe.combine")
CENSUS_ABSENT = ()

#: six, where a dense member of the same family adds four: the mixture contributes the
#: sequence-parallel pair.
WALK_ADDS = (
    "collectives.all_gather",
    "collectives.cp_gather",
    "collectives.row_parallel",
    "collectives.sp_gather",
    "collectives.sp_scatter",
    "collectives.tp_copy",
)

#: The fused-eh glue, and the mirrored decoder row's own projections.
MTP_HELD = ("mtp.0.proj.weight", "mtp.0.layers.mixer.q")


def test_a_trainer_at_tp1_leaves_nothing_waiting_but_the_seams_it_does_not_need():
    """At TP=1, only configuration-absent or unnecessary communication slots remain unfilled."""
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert {slot for slots in waiting.values() for slot in slots} == {"shared_row_parallel"}
    assert all(verb.startswith("nothing does:") for slots in waiting.values() for verb in slots.values())


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter."""
    model = Model(F.configs(F.tiny_hf())[0], device="meta")
    place(model, F.placement(side="engine"), op_table=OpTable(mode="reference"))
    waiting = engine_waiting(model)
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """All resolved stages must carry provider provenance rather than fixture-callable
    substitutions.
    """
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
    assert head["lm_head_slice"].op == "logprobs.lm_head_slice"
    assert head["log_softmax"].op == "logprobs.log_softmax"
