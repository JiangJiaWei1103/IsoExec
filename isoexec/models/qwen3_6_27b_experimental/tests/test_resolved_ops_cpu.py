"""The op census this folder does NOT author -- and the gate SELECTION that is this port's finding.

The driver and the shared census cases are :mod:`isoexec.models.tests._ported_resolution`.

THE SWISH GATE, AND THE GAP UNDER IT
====================================

Qwen3.6-27B declares ``output_gate_type: "swish"``; every Qwen3.5 checkpoint gates by a sigmoid.
Those are two FUNCTIONS of one ``gate`` tensor -- same name, same shape, same dtype, same shard
axis -- so nothing in PROOF 1 or PROOF 3 can tell them apart and the whole weight of the
distinction falls on which implementation the composition resolves.

The component tier asks the right question: ``isoexec.nn.Attention._place`` passes ``gate`` as a
SELECTOR (``facts``) and as a recorded input, exactly as ``RMSNorm`` passes its convention. On an
accelerator that selector is honoured -- ``ops/attention/resolve.py::GATES`` maps ``"swish"`` to the
``eager_swish`` impl and ``ops/attention/spec.py`` declares it -- and the tests below assert the
registry really holds both, so the claim is not about a name in a comment.

On a NON-ACCELERATOR host it is not honoured, and that is the finding this port surfaced.
``ops/reference.py`` binds one ``attention.gate`` implementation, ``ref.sigmoid_gate``, and the
reference arm of ``isoexec.nn._resolve.resolve`` looks a flat op id up without consulting ``facts``
(only ``convention`` selects there, through ``NORM_CONVENTIONS``). So a swish-gated model placed on
CPU resolves the SIGMOID kernel while recording ``inputs={"gate": "swish"}`` -- a record that says
one function and a callable that is another, which is the exact failure mode the slot mechanism
exists to make impossible, in the one place it currently is not.

It is not a fault of this folder and it cannot be fixed from here: the fix is a second
``attention.gate`` binding in ``ops/reference.py`` plus a selector for it, both outside
``isoexec/models/``. What this file does instead is prove the gap BY NAME, so that it is a finding
on the record rather than a silence -- and so that the day the binding lands, these cases fail and
say what changed.
"""

from __future__ import annotations

from isoexec.models.qwen3_6_27b_experimental import Model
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
    """The half of the mechanism that works: the family's domain, and the registry's declaration.

    Read from ``ops/attention``'s own tables rather than restated, so this case fails if the
    family ever stops serving swish -- which would make the 27B unrunnable on the arch it ships on.
    """
    from isoexec.ops._resolve import registry
    from isoexec.ops.attention.resolve import GATES

    assert GATES["swish"][0] == "eager_swish" and GATES["sigmoid"][0] == "compiled_sigmoid_gate_fp32"
    declared = registry().get_op("attention.gate").impls
    assert set(declared) == {"eager_swish", "compiled_sigmoid_gate_fp32"}


def test_the_reference_tier_has_only_the_sigmoid_gate_and_this_folder_cannot_fix_it():
    """THE FINDING. On a non-accelerator host a swish model resolves the sigmoid kernel, silently.

    Asserted rather than described, in both halves:

    * ``ops/reference.py`` binds exactly one ``attention.gate``, and it is the sigmoid;
    * placing a ``swish`` component on this host therefore fills the slot with that impl while the
      record says ``swish``.

    The second assertion is a TRIPWIRE, not an endorsement. When ``ops/reference.py`` grows a
    swish binding and a selector for it, this case fails, and the failure is the notice that the
    forward-parity proof in this folder has stopped excluding the gate stage.
    """
    from isoexec.ops.norms.reference import NORM_CONVENTIONS
    from isoexec.ops.reference import reference_table

    table = reference_table()
    assert table["attention.gate"].impl_id == "ref.sigmoid_gate"
    # The mechanism that DOES select in the reference tier is keyed on norm conventions only, so
    # there is no door here for a gate function to be asked for.
    assert "attention.gate" not in NORM_CONVENTIONS

    model = F.component(F.tiny_hf())
    resolved = resolved_ops(model)["lm.layers.3.mixer"]["gate"]
    assert resolved.inputs == {"gate": "swish"}
    assert resolved.impl == "ref.sigmoid_gate", (
        "ops/reference.py grew a second attention.gate binding -- update this folder's "
        "forward-parity docstring, which currently excludes the gate stage from what it proves"
    )


def test_the_incumbent_oracle_reaches_the_same_reference_gate():
    """And the oracle has the same gap, which is why the parity proof cannot cover this stage.

    Both tiers are handed ``ops/reference.py``; neither selects on the gate function. So the two
    sides of PROOF 2 agree about the gate for the same wrong reason, and a comparison between them
    says nothing about it either way. Naming that here is what keeps PROOF 2 from reading as a
    proof of something it does not prove.
    """
    incumbent = F.incumbent(F.tiny_hf(), device="meta")
    assert incumbent.lm.layers[3].mixer.ops["attention.gate"].impl_id == "ref.sigmoid_gate"
    component = F.component(F.tiny_hf(), device="meta")
    assert resolved_ops(component)["lm.layers.3.mixer"]["gate"].impl == "ref.sigmoid_gate"


# -- the census ------------------------------------------------------------------------------------


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The third fill path, seen from the model: an engine's cores wait for the adapter."""
    waiting = engine_waiting(F.component(F.tiny_hf(), device="meta", side="engine"))
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row; its GATE is resolved, not waiting
    assert waiting["lm.layers.0"] == []
    assert waiting["lm.layers.0.mlp"] == []


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """In particular, this folder does not reach for a bare callable to paper over the gate gap."""
    model = F.component(F.tiny_hf())
    assert_no_test_provider(model)
    assert resolved_ops(model)["lm.layers.3.mixer"]["gate"].provider == "ops.reference"
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
