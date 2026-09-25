"""The op census this folder does NOT author -- and the gate SELECTION that is this port's finding.

``isoexec/models/qwen3_6_27b/`` needs no census file either: the incumbent's census is a fold over
the materialized layer table (``schema/kinds.py::census``). What this proves is that the fold can go
too: every op family that fold reaches has an OWNER in the composed model's slots, read off the
modules that will execute them, with nothing authored anywhere in this folder.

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
from isoexec.nn import inventory, place, resolved_ops, verify_placed
from isoexec.schema.kinds import census

from . import _fixtures as F


def _owned(model) -> dict[str, set[str]]:
    """``{op id: {impl ids}}`` over every slot of every placed component."""
    out: dict[str, set[str]] = {}
    for slots in resolved_ops(model).values():
        for resolved in slots.values():
            for op in resolved.ops:
                out.setdefault(op, set()).add(resolved.impl)
    return out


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


def test_every_op_the_census_reaches_has_an_owner_in_the_composition():
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    owned = _owned(F.component(hf))
    reached = {decl.op_family for decl in census(incumbent_cfg)}
    # Guard the guard: a census that reached nothing would make the line below vacuous, and so would
    # a composition that owned nothing -- ``missing`` is a DIFFERENCE, and an empty left operand is
    # empty for the wrong reason.
    assert {"mlp.act", "attention.core.gqa", "attention.gate", "gdn.core"} <= reached
    assert owned, "the composed model owns no ops; nothing resolved"
    missing = sorted(reached - set(owned))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"


def test_neither_the_census_nor_the_composition_reaches_a_mixture_op():
    """The dense delta from the 35B-A3B, from both sides at once."""
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    owned = _owned(F.component(hf))
    reached = {decl.op_family for decl in census(incumbent_cfg)}
    assert not [op for op in owned if op.startswith("moe.")]
    assert not [op for op in reached if op.startswith("moe.")]
    assert "mlp.act" in owned


def test_the_ops_the_walk_adds_are_the_placement_seams():
    """THREE here where the 35B-A3B adds five: no mixture means no sequence-parallel pair."""
    hf = F.tiny_hf()
    _, incumbent_cfg = F.configs(hf)
    extra = sorted(set(_owned(F.component(hf))) - {decl.op_family for decl in census(incumbent_cfg)})
    assert extra == ["collectives.all_gather", "collectives.cp_gather", "collectives.row_parallel",
                     "collectives.tp_copy"]


def test_a_trainer_at_tp1_leaves_no_slot_waiting_on_anything():
    """Every gate this composition has is bound before the forward."""
    assert {site: slots for site, slots in verify_placed(F.component(F.tiny_hf())).items() if slots} == {}


def test_an_engine_leaves_exactly_the_cache_bearing_cores_for_attach_core():
    """The component never sees the engine's KV cache or state pool, so the core slot refuses until
    ``attach_core`` fills it -- and a GDN row's convolution waits on the same verb."""
    model = F.component(F.tiny_hf(), device="meta", side="engine")
    waiting = {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }
    assert waiting["lm.layers.0.mixer"] == ["conv", "core"]  # a GDN row
    assert waiting["lm.layers.3.mixer"] == ["core"]  # a softmax row; its GATE is resolved, not waiting
    assert waiting["lm.layers.0"] == []
    assert waiting["lm.layers.0.mlp"] == []


def test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything():
    """The MTP row is held, not executed -- so the three EXECUTION walks skip it whole."""
    hf = F.tiny_hf()
    for side in ("trainer", "engine"):
        model = Model(F.configs(hf)[0], device="meta")
        placed = place(model, F.placement(side=side))
        assert [site for site in placed if site.startswith("mtp")] == [], side
        assert [site for site in resolved_ops(model) if site.startswith("mtp")] == [], side
        assert [site for site in verify_placed(model) if site.startswith("mtp")] == [], side


def test_the_mtp_tensors_are_still_loaded_sharded_and_synced():
    model = F.component(F.tiny_hf(), device="meta")
    held = [name for name in inventory(model) if name.startswith("mtp.")]
    assert held, "the MTP row holds tensors"
    assert "mtp.0.proj.weight" in held
    assert "mtp.0.layers.mixer.gate" in held  # the mirrored row is an attention row, gate included
    assert "mtp.0.layers.mlp.gate" in held


def test_a_trainer_records_no_test_provider_anywhere_in_the_composition():
    """``provider="test"`` is what ``OpSlots`` stamps on a slot filled with a bare callable. A
    production trainer must have none -- and in particular, this folder does not reach for one to
    paper over the gate gap above."""
    model = F.component(F.tiny_hf())
    substituted = {
        f"{site}.{slot}": resolved.impl
        for site, slots in resolved_ops(model).items()
        for slot, resolved in slots.items()
        if resolved.provider == "test"
    }
    assert substituted == {}
    assert resolved_ops(model)["lm.layers.3.mixer"]["gate"].provider == "ops.reference"
    head = resolved_ops(model)["lm.head"]
    assert set(head) == {"head", "lm_head_slice", "log_softmax", "tp_copy"}
