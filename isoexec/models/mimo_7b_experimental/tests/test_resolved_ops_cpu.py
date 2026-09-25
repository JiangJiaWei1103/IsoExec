"""The op census this folder does NOT author -- and the SELECTION that lets it not author one.

``isoexec/models/mimo_7b/`` needs no census file either: the incumbent's census is a fold over the
materialized layer table (``schema/kinds.py::census``). What this proves is that the fold can go
too: every op family that fold reaches has an OWNER in the composed model's slots, read off the
modules that will execute them, with nothing authored anywhere in this folder.

THE GAMMA CONVENTION
====================

MiMo holds a PLAIN gamma at every decoder norm (``config.py::NORM == "rms"``); Qwen3.5 holds
``gamma - 1``. Those are two functions of one checkpoint, so ``ops/reference.py`` states one
implementation per convention under each ``norms.*`` op id (``NORM_CONVENTIONS``) and
``isoexec.nn.resolve`` SELECTS between them on the convention the component was constructed with.
The first tests in this file are that mechanism seen from a model: the selection runs, the two
implementations are shown to be different functions BITWISE rather than asserted to be, and a
convention nothing states refuses by name instead of falling back to the one that is bound.

This is what the port's finding turned into. The refusal it found was correct and is still here --
what was missing was a BINDING and the vocabulary to ask for it, not an implementation: ``ref_rms``
was already written and already bound under ``norms.mla``, and ``resolve`` had no way to ask for a
convention the flat reference table did not serve. Nothing in this folder states the arithmetic, and
there is no fixture-local table: ``_fixtures.MIMO_NORM_CONVENTIONS`` is a name.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.norms.reference import NORM_CONVENTIONS, ref_rms, ref_rms_zero_centered
from isoexec.ops.reference import reference_table
from isoexec.models.mimo_7b_experimental import Model
from isoexec.nn import OpResolutionError, place, resolve, resolved_ops, verify_placed
from isoexec.schema.kinds import census

from . import _fixtures as F

# -- the selection ---------------------------------------------------------------------------------


def test_both_tiers_place_mimo_at_the_plain_gamma_convention():
    """The port's finding, closed: neither tier needs anything this folder wrote.

    The component tier says ``rms`` in a constructor argument and ``resolve`` selects the binding
    that states it; the incumbent, which is handed a flat ``OpTable`` and has no selector, says the
    same word to ``reference_table``. Both used to refuse here with
    ``binding convention 'rms_zero_centered' != model convention 'rms'``.
    """
    cfg, _ = F.configs(F.tiny_hf())
    place(Model(cfg, device="meta"), F.placement())  # no redirection, no fixture table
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

    ``isoexec.nn.resolve`` is the public door an author writing a component this tier does not ship
    fills a slot through, so this is the refusal such an author gets -- and the one the shipped
    components get too, since they reach the same call.
    """
    with pytest.raises(OpResolutionError) as excinfo:
        resolve("norms.rms.pre_attn", site="lm.layers.0.pre_attn_norm.norm", convention="rms_ones_centered")
    message = str(excinfo.value)
    assert "norms.rms.pre_attn" in message and "'rms_ones_centered'" in message
    assert "('rms_zero_centered', 'rms')" in message
    # The same door, for an op id that states ONE convention: no plain-gamma q/k norm exists.
    with pytest.raises(OpResolutionError, match=r"on offer: \('rms_zero_centered',\)"):
        resolve("norms.qk", site="lm.layers.0.mixer.qk_norm", convention="rms")


def test_one_implementation_carries_both_bindings():
    """No second copy of the arithmetic: ``ref_rms`` is bound under four op ids and written once."""
    assert {NORM_CONVENTIONS[op]["rms"].fn for op in F.PLAIN_RMS_OPS} == {ref_rms}
    assert NORM_CONVENTIONS["norms.mla"]["rms"] is NORM_CONVENTIONS["norms.rms.final"]["rms"]
    assert {NORM_CONVENTIONS[op]["rms"].impl_id for op in F.PLAIN_RMS_OPS} == {"ref.rms"}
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


def _owned(model) -> dict[str, set[str]]:
    """``{op id: {impl ids}}`` over every slot of every placed component.

    ``ResolvedOp.ops`` is the whole statement: a composed or fused stage lists every op id whose
    bits it computes, so the softmax row's rotation appears here under the stage's impl exactly as
    it appears in the census as an op of its own.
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
    assert {"mlp.act", "attention.core.gqa", "rope.apply", "norms.rms.pre_attn"} <= reached
    assert owned, "the composed model owns no ops; nothing resolved"
    missing = sorted(reached - set(owned))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"
    # And the census of a row with no q/k norm and no output gate reaches neither op id, so the
    # composition owning neither is agreement rather than a hole.
    assert "norms.qk" not in owned and "attention.gate" not in owned
    assert reached.isdisjoint({"norms.qk", "attention.gate"})


def test_the_ops_the_walk_adds_are_the_placement_seams():
    """The walk reports MORE than the census: the collectives, which the census cannot see.

    A fold over a layer table has no placement to fold over, so the movement a rank actually runs is
    exactly the part the incumbent census leaves out -- and it is the part that differs between a
    TP=1 trainer and a TP=8 engine. MiMo adds three where the Qwen hybrid adds five: no mixture
    means no sequence-parallel gather/scatter pair around one.
    """
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    extra = sorted(set(_owned(F.component(hf))) - {decl.op_family for decl in census(incumbent_cfg)})
    assert extra == ["collectives.all_gather", "collectives.cp_gather", "collectives.row_parallel",
                     "collectives.tp_copy"]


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
    """The third fill path, seen from the model: an engine's cores wait for the adapter.

    The component never sees the engine's KV cache, so the slot refuses until ``attach_core`` fills
    it. Every MiMo row is a softmax row, so every row waits on exactly one core and nothing else.
    """
    model = F.component(F.tiny_hf(), side="engine")
    waiting = {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }
    assert waiting["lm.layers.0.mixer"] == waiting["lm.layers.1.mixer"] == ["core"]
    assert waiting["lm.layers.0"] == []  # the residual seams resolve on both sides
    assert sorted(waiting["lm.head"]) == []  # the head's engine stages are unbound for the ADAPTER
    assert set(verify_placed(model)["lm.head"]) == {"lm_head_slice", "log_softmax"}


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """``provider="test"`` is what ``OpSlots`` stamps on a slot filled with a bare callable, so that
    a substituted op is visible in the identity report. A production trainer must have none.

    Nothing in this folder can make it have one any more: there is no fixture table and no redirect
    of ``isoexec.nn``'s internals, so every slot of the placed model holds a ``ResolvedOp`` the
    tier's own resolver built, with a real impl id from ``ops/reference.py`` and the reference
    provider. A fixture that injected callables instead would show up here.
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
