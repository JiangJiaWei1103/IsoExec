"""The op census this folder does NOT author -- and the SELECTION that lets it not author one.

The driver and the shared census cases are :mod:`isoexec.models.tests._ported_resolution`.

THE GAMMA CONVENTION
====================

MiMo holds a PLAIN gamma at every decoder norm (``config.py::NORM == "rms"``); Qwen3.5 holds
``gamma - 1``. Those are two functions of one checkpoint, so ``ops/reference.py`` states one
implementation per convention under each ``norms.*`` op id (``NORM_CONVENTIONS``) and
``isoexec.ops.table.OpTable.bind`` SELECTS between them on the convention the component was constructed with.
The first tests in this file are that mechanism seen from a model: the selection runs, the two
implementations are shown to be different functions BITWISE rather than asserted to be, and a
convention nothing states refuses by name instead of falling back to the one that is bound.

Nothing in this folder states the arithmetic, and there is no fixture-local table:
``_fixtures.MIMO_NORM_CONVENTIONS`` is a name.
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

from . import _fixtures as F

FIXTURES = F
MODEL = Model

CENSUS_REACHES = ("mlp.act", "attention.core.gqa", "rope.apply", "norms.rms.pre_attn")
#: A row with no q/k norm and no output gate reaches neither op id, so the composition owning
#: neither is agreement rather than a hole.
CENSUS_ABSENT = ("norms.qk", "attention.gate")

#: THREE plus the copy, where the Qwen hybrid adds six: no mixture means no sequence-parallel
#: gather/scatter pair around one.
WALK_ADDS = (
    "collectives.all_gather",
    "collectives.cp_gather",
    "collectives.row_parallel",
    "collectives.tp_copy",
)


# -- the selection ---------------------------------------------------------------------------------


def test_both_tiers_place_mimo_at_the_plain_gamma_convention():
    """The port's finding, closed: neither tier needs anything this folder wrote.

    The component tier says ``rms`` in a constructor argument and ``resolve`` selects the binding
    that states it; the incumbent, which is handed a flat ``OpTable`` and has no selector, says the
    same word to ``reference_table``. Both used to refuse here with
    ``binding convention 'rms_zero_centered' != model convention 'rms'``.
    """
    cfg, _ = F.configs(F.tiny_hf())
    place(Model(cfg, device="meta"), F.placement(), op_table=OpTable(mode="reference"))  # no redirection, no fixture table
    F.incumbent(F.tiny_hf(), device="meta")
    assert F.MIMO_NORM_CONVENTIONS == dict.fromkeys(F.PLAIN_RMS_OPS, "rms")


def test_the_two_conventions_are_different_functions_in_bits():
    """Why selecting matters: ``ref_rms`` and ``ref_rms_zero_centered`` disagree on every element.

    Asserted on BIT PATTERNS of one input, not on a tolerance -- the whole claim is that a norm
    resolved under the wrong convention returns plausible numbers, so "plausible" cannot be the
    test. ``gamma`` and ``gamma - 1`` read the same bytes and mean different weights.
    """
    x = torch.randn(9, 32, generator=torch.Generator().manual_seed(11), dtype=torch.float32).to(torch.bfloat16)
    w = torch.randn(32, generator=torch.Generator().manual_seed(12), dtype=torch.float32).to(torch.bfloat16)
    plain, zero_centered = F.bits(ref_rms(x, w, 1e-5)), F.bits(ref_rms_zero_centered(x, w, 1e-5))
    assert plain.shape == zero_centered.shape == (9, 32)
    assert int((plain != zero_centered).sum()) == plain.numel()
    # And the one gamma at which they DO agree is the one the +-1 mapping moves: w = gamma - 1
    # against w = gamma is the same function only where the two gammas coincide.
    ones = torch.ones(32, dtype=torch.bfloat16)
    assert torch.equal(F.bits(ref_rms(x, ones, 1e-5)), F.bits(ref_rms_zero_centered(x, ones - 1.0, 1e-5)))


def test_a_convention_no_binding_states_refuses_by_name():
    """Selection is not a fallback: it names the op, what was asked for, and what is on offer.

    ``isoexec.ops.table.OpTable.bind`` is the public door an author writing a component this tier does not ship
    fills a slot through, so this is the refusal such an author gets -- and the one the shipped
    components get too, since they reach the same call.
    """
    with pytest.raises(OpResolutionError) as excinfo:
        OpTable(mode="reference").bind("norms.rms.pre_attn", site="lm.layers.0.pre_attn_norm.norm", convention="rms_ones_centered")
    message = str(excinfo.value)
    assert "norms.rms.pre_attn" in message and "'rms_ones_centered'" in message
    assert "('rms_zero_centered', 'rms')" in message
    # The same door, for an op id that states ONE convention: no plain-gamma q/k norm exists.
    with pytest.raises(OpResolutionError, match=r"on offer: \('rms_zero_centered',\)"):
        OpTable(mode="reference").bind("norms.qk", site="lm.layers.0.mixer.qk_norm", convention="rms")


def test_one_implementation_carries_both_bindings():
    """No second copy of the arithmetic: ``ref_rms`` is bound under four op ids and written once."""
    assert {NORM_CONVENTIONS[op]["rms"].fn for op in F.PLAIN_RMS_OPS} == {ref_rms}
    assert NORM_CONVENTIONS["norms.mla"]["rms"].fn is NORM_CONVENTIONS["norms.rms.final"]["rms"].fn
    assert {NORM_CONVENTIONS[op]["rms"].impl for op in F.PLAIN_RMS_OPS} == {"ref.rms"}
    # The DEFAULT is untouched, so every model that resolved before still resolves the same
    # function: a table built with no conventions argument still binds the zero-centred form.
    default, plain = reference_table(), reference_table(conventions=F.MIMO_NORM_CONVENTIONS)
    for op in F.PLAIN_RMS_OPS:
        assert default[op].fn is ref_rms_zero_centered and default[op].pins["convention"] == "rms_zero_centered"
        assert plain[op].fn is ref_rms and plain[op].pins["convention"] == "rms"
    # And the flat table refuses the same pairs the selector does, in its own vocabulary.
    for bad in ({"norms.qk": "rms"}, {"mlp.act": "rms"}):
        with pytest.raises(ValueError, match="reference_table"):
            reference_table(conventions=bad)


# -- the census ------------------------------------------------------------------------------------


def test_the_plain_gamma_convention_is_recorded_on_every_norm_the_model_resolved():
    """The convention is an INPUT of the resolution, not only a check that passed.

    Two peers that each hold a self-consistent gamma under DIFFERENT conventions each pass their own
    local check and disagree by a factor the weights do not carry, so the value has to reach the
    record a peer reads. Every one of this model's seven norm sites records ``rms``.
    """
    ops = resolved_ops(F.component(F.tiny_hf()))
    norms = {site: slots["norm"] for site, slots in ops.items() if "norm" in slots}
    assert len(norms) == 2 * 2 + 1  # two per row, plus the final norm
    assert {r.inputs["convention"] for r in norms.values()} == {"rms"}
    assert {r.impl for r in norms.values()} == {"ref.rms"}
    assert {r.op for r in norms.values()} == {"norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"}


def test_a_trainer_at_tp1_leaves_nothing_waiting_but_the_slots_this_row_has_no_use_for():
    """``verify_placed`` names every unfilled slot and the verb that fills it.

    At TP=1 on a trainer the only entries are statements that nothing fills them -- and for MiMo
    those entries ARE the architecture: an ungated row's ``gate`` and an un-normed row's ``qk_norm``
    wait for nothing at all, which is the component saying in the record that this row has neither.
    """
    waiting = {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots}
    assert {slot for slots in waiting.values() for slot in slots} == {"gate", "qk_norm"}
    assert all(verb.startswith("nothing does:") for slots in waiting.values() for verb in slots.values())


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """Every MiMo row is a softmax row, so every row waits on exactly one core and nothing else."""
    model = F.component(F.tiny_hf(), side="engine")
    waiting = engine_waiting(model)
    assert waiting["lm.layers.0.mixer"] == waiting["lm.layers.1.mixer"] == ["core"]
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides
    assert sorted(waiting["lm.head"]) == []  # the head's engine stages are unbound for the ADAPTER
    assert set(verify_placed(model)["lm.head"]) == {"lm_head_slice", "log_softmax"}


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
    assert head["lm_head_slice"].op == "logprobs.lm_head_slice"
    assert head["log_softmax"].op == "logprobs.log_softmax"
