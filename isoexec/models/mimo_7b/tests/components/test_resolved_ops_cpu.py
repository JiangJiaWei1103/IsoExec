"""CPU checks of resolved operation ownership and deferred engine slots for MiMo-7B. Plain-gamma
norms, biased QKV projections and exact MTP exclusions are preserved.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable, OpResolutionError

import pytest
import torch

from isoexec.ops.norms.reference import NORM_CONVENTIONS, ref_rms, ref_rms_zero_centered
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.models.mimo_7b import Model
from isoexec.models.tests._ported_resolution import (  # noqa: F401  (the cases this folder owes)
    assert_no_test_provider,
    engine_waiting,
    test_every_op_the_census_reaches_has_an_owner_in_the_composition,
    test_the_ops_the_walk_adds_are_the_placement_seams,
)
from isoexec.nn import place, resolved_ops, verify_placed

from isoexec.models.mimo_7b.tests.components import _fixtures as F

FIXTURES = F
MODEL = Model

CENSUS_REACHES = ("mlp.act", "attention.core.gqa", "rope.apply", "norms.rms.pre_attn")
#: A row with no q/k norm and no output gate reaches neither op id, so the composition owning
#: neither is agreement rather than a hole.
CENSUS_ABSENT = ("norms.qk", "attention.gate")

#: three plus the copy, where the Qwen hybrid adds six: no mixture means no sequence-parallel
#: gather/scatter pair around one.
WALK_ADDS = (
    "collectives.all_gather",
    "collectives.cp_gather",
    "collectives.row_parallel",
    "collectives.tp_copy",
)




def test_both_tiers_place_mimo_at_the_plain_gamma_convention():
    """Both composed selection and the incumbent reference table resolve plain-gamma rms."""
    cfg, _ = F.configs(F.tiny_hf())
    place(Model(cfg, device="meta"), F.placement(), op_table=OpTable(mode="reference"))  # no redirection, no fixture table
    F.incumbent(F.tiny_hf(), device="meta")
    assert F.MIMO_NORM_CONVENTIONS == dict.fromkeys(F.PLAIN_RMS_OPS, "rms")


def test_the_two_conventions_are_different_functions_in_bits():
    """The same stored bytes under plain and zero-centered conventions must produce different bit
    patterns.
    """
    x = torch.randn(9, 32, generator=torch.Generator().manual_seed(11), dtype=torch.float32).to(torch.bfloat16)
    w = torch.randn(32, generator=torch.Generator().manual_seed(12), dtype=torch.float32).to(torch.bfloat16)
    plain, zero_centered = F.bits(ref_rms(x, w, 1e-5)), F.bits(ref_rms_zero_centered(x, w, 1e-5))
    assert plain.shape == zero_centered.shape == (9, 32)
    assert int((plain != zero_centered).sum()) == plain.numel()
    # And the one gamma at which they do agree is the one the +-1 mapping moves: w = gamma - 1
    # against w = gamma is the same function only where the two gammas coincide.
    ones = torch.ones(32, dtype=torch.bfloat16)
    assert torch.equal(F.bits(ref_rms(x, ones, 1e-5)), F.bits(ref_rms_zero_centered(x, ones - 1.0, 1e-5)))


def test_a_convention_no_binding_states_refuses_by_name():
    """An unsupported convention must identify the operation and available bindings in its refusal."""
    with pytest.raises(OpResolutionError) as excinfo:
        OpTable(mode="reference").bind("norms.rms.pre_attn", site="lm.layers.0.pre_attn_norm.norm", convention="rms_ones_centered")
    message = str(excinfo.value)
    assert "norms.rms.pre_attn" in message and "'rms_ones_centered'" in message
    assert "('rms_zero_centered', 'rms')" in message
    # The same door, for an op id that states one convention: no plain-gamma q/k norm exists.
    with pytest.raises(OpResolutionError, match=r"on offer: \('rms_zero_centered',\)"):
        OpTable(mode="reference").bind("norms.qk", site="lm.layers.0.mixer.qk_norm", convention="rms")


def test_one_implementation_carries_both_bindings():
    """No second copy of the arithmetic: ``ref_rms`` is bound under four op ids and written once."""
    assert {NORM_CONVENTIONS[op]["rms"].fn for op in F.PLAIN_RMS_OPS} == {ref_rms}
    assert NORM_CONVENTIONS["norms.mla"]["rms"].fn is NORM_CONVENTIONS["norms.rms.final"]["rms"].fn
    assert {NORM_CONVENTIONS[op]["rms"].impl for op in F.PLAIN_RMS_OPS} == {"ref.rms"}
    # The default is untouched, so every model that resolved before still resolves the same
    # function: a table built with no conventions argument still binds the zero-centred form.
    default, plain = reference_table(), reference_table(conventions=F.MIMO_NORM_CONVENTIONS)
    for op in F.PLAIN_RMS_OPS:
        assert default[op].fn is ref_rms_zero_centered and default[op].pins["convention"] == "rms_zero_centered"
        assert plain[op].fn is ref_rms and plain[op].pins["convention"] == "rms"
    # And the flat table refuses the same pairs the selector does, in its own vocabulary.
    for bad in ({"norms.qk": "rms"}, {"mlp.act": "rms"}):
        with pytest.raises(ValueError, match="reference_table"):
            reference_table(conventions=bad)




def test_the_plain_gamma_convention_is_recorded_on_every_norm_the_model_resolved():
    """Every plain-gamma norm must record rms as an input so peer comparison can detect convention
    differences.
    """
    ops = resolved_ops(F.component(F.tiny_hf()))
    norms = {site: slots["norm"] for site, slots in ops.items() if "norm" in slots}
    assert len(norms) == 2 * 2 + 1  # two per row, plus the final norm
    assert {r.inputs["convention"] for r in norms.values()} == {"rms"}
    assert {r.impl for r in norms.values()} == {"ref.rms"}
    assert {r.op for r in norms.values()} == {"norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"}


def test_a_trainer_at_tp1_leaves_nothing_waiting_but_the_slots_this_row_has_no_use_for():
    """MiMo leaves only absent output-gate and q/k-norm slots unfilled."""
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert {slot for slots in waiting.values() for slot in slots} == {"gate", "qk_norm"}
    assert all(verb.startswith("nothing does:") for slots in waiting.values() for verb in slots.values())


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """Every MiMo row is a softmax row, so every row waits on exactly one core and nothing else."""
    model = F.component(F.tiny_hf(), side="engine")
    waiting = engine_waiting(model)
    assert waiting["lm.layers.0.mixer"] == waiting["lm.layers.1.mixer"] == ["core"]
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides
    assert sorted(waiting["lm.head"]) == []  # the head's engine stages are unbound for the adapter
    assert set(verify_placed(model)["lm.head"]) == {"lm_head_slice", "log_softmax"}


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
    assert head["lm_head_slice"].op == "logprobs.lm_head_slice"
    assert head["log_softmax"].op == "logprobs.log_softmax"
