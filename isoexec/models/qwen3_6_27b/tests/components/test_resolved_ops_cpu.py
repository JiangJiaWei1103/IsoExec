"""Execution census and family-owned swish selection for Qwen3.6-27B.

Reference and production builds select the checkpoint's declared gate. Numerical
regressions independently check swish, so composition parity cannot conceal two
models resolving the same incorrect gate.
"""

from __future__ import annotations

from isoexec.models.qwen3_6_27b import Model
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

CENSUS_REACHES = ("mlp.act", "attention.core.gqa", "attention.gate", "gdn.core")
CENSUS_ABSENT = ()

#: FOUR here where the 35B-A3B adds six: no mixture means no sequence-parallel pair.
WALK_ADDS = (
    "collectives.all_gather",
    "collectives.cp_gather",
    "collectives.row_parallel",
    "collectives.tp_copy",
)

#: The fused-eh glue, and the mirrored row -- an attention row, gate included -- with its dense MLP.
MTP_HELD = ("mtp.0.proj.weight", "mtp.0.layers.mixer.gate", "mtp.0.layers.mlp.gate")


# -- the gate: what is carried, what is selected, and what is not ----------------------------------


def test_the_declared_gate_function_reaches_the_component_and_its_record():
    """The 27B's delta, followed from the checkpoint key to the resolution a peer reads.

    Every attention row of the placed model carries ``out_gate="swish"`` and records it as a
    declared INPUT of ``attention.gate``. That much the component tier gets right on every host:
    two peers that each gated self-consistently under different functions would differ here, which
    is what makes the difference visible to the handshake even where the local binding is wrong.
    """
    model = F.component(F.tiny_hf())
    gates = {site: slots["gate"] for site, slots in resolved_ops(model).items() if "gate" in slots}
    assert set(gates) == {"lm.layers.3.mixer"}  # one attention row in the tiny hybrid
    (resolved,) = gates.values()
    assert resolved.op == "attention.gate"
    assert resolved.inputs == {"gate": "swish"}
    # Two attention mixers carry it: the one decoder row, and the MTP row's mirrored copy --
    # which is HELD and not executed, so it has no resolution and only the first is above.
    assert [m.out_gate for m in model.modules() if hasattr(m, "out_gate")] == ["swish", "swish"]


def test_the_accelerator_family_states_two_gate_implementations_and_selects_on_the_key():
    """The production family's domain and registry declaration.

    Read from ``ops/attention``'s own tables rather than restated, so this case fails if the
    family ever stops serving swish -- which would make the 27B unrunnable on the arch it ships on.
    """
    from isoexec.ops._resolve import registry
    from isoexec.ops.attention.resolve import GATES

    assert GATES["swish"][0] == "eager_swish" and GATES["sigmoid"][0] == "compiled_sigmoid_gate_fp32"
    declared = registry().get_op("attention.gate").impls
    assert set(declared) == {"eager_swish", "compiled_sigmoid_gate_fp32"}


def test_the_reference_tier_selects_swish_and_records_the_actual_variant():
    from isoexec.ops.attention.reference import GATE_BINDINGS

    assert set(GATE_BINDINGS) == {"sigmoid", "swish"}
    model = F.component(F.tiny_hf())
    resolved = resolved_ops(model)["lm.layers.3.mixer"]["gate"]
    assert resolved.inputs == {"gate": "swish"}
    assert resolved.impl == "ref.swish_gate"
    assert resolved.fn is GATE_BINDINGS["swish"].fn


def test_the_incumbent_oracle_explicitly_selects_the_checkpoint_gate():
    incumbent = F.incumbent(F.tiny_hf(), device="meta")
    assert incumbent.lm.layers[3].mixer.ops["attention.gate"].impl_id == "ref.swish_gate"
    component = F.component(F.tiny_hf(), device="meta")
    assert resolved_ops(component)["lm.layers.3.mixer"]["gate"].impl == "ref.swish_gate"


# -- the census ------------------------------------------------------------------------------------


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter."""
    waiting = engine_waiting(F.component(F.tiny_hf(), device="meta", side="engine"))
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row; its GATE is resolved, not waiting
    assert waiting["lm.layers.0"] == []
    assert waiting["lm.layers.0.mlp"] == []


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """All operations, including swish, use the normal family binding path."""
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    assert resolved_ops(model)["lm.layers.3.mixer"]["gate"].provider == "ops.reference"
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
