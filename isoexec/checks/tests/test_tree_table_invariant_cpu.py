"""Compare placed trees with independently authored reference tables. Require equal operations,
equivalence classes, and shared input values; enumerate tree-only constructor inputs exactly.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable as ReferenceOpTable

import dataclasses

import pytest

from isoexec.checks import Refusal
from isoexec.tests.incumbent.checks import (
    REFERENCE_PROVIDER,
    SubstitutedImpl,
    UnfilledSlot,
    UnregisteredImpl,
    execution_view,
    records_from_table,
    records_from_tree,
)
from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.core.registry_build import build_registry
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.nn import place, resolved_ops

from isoexec.checks.tests._trees import placement

# The leaf plan ``ops/reference.py`` states, so the fixed reduction tree the row-parallel seams
# build is the one the plain-torch composition was written for.
LEAVES, LEAF_DTYPE = 8, "bf16"


def _uncalled(*args, **kwargs):
    """Fail if a composition-only test executes a binding."""
    raise AssertionError("the invariant folds a composition; it never calls one")


def placed_model(*, tp: int = 1, side: str = "trainer") -> Model:
    """Construct and place the Qwen component model on meta."""
    model = Model(import_hf(TINY_MOE_HF), device="meta")
    place(model, placement(tp=tp, side=side), op_table=ReferenceOpTable(mode="reference"))
    return model


# Independent reference composition: GDN owns its in-kernel normalization and gate.
COMPOSITION: dict[str, tuple[str, dict[str, str], dict[str, object]]] = {
    "attention.core.gqa": ("ref.attention", {}, {}),
    "attention.gate": ("ref.sigmoid_gate", {}, {}),
    "collectives.row_parallel": ("ref.leaf_tree", {}, {"leaves": LEAVES, "leaf_dtype": LEAF_DTYPE}),
    "conv.short": ("ref.conv_silu", {}, {}),
    "embed.lookup": ("ref.embedding", {}, {}),
    "gdn.core": (
        "ref.gdn_recurrent",
        {"gdn.l2norm": "ref.gdn_recurrent", "gdn.gating": "ref.gdn_recurrent"},
        {},
    ),
    "logprobs.head": ("ref.head_bf16", {}, {}),
    "logprobs.lm_head_slice": ("ref.identity", {}, {}),
    "logprobs.log_softmax": ("ref.log_softmax", {}, {}),
    "mm": ("ref.mm", {}, {}),
    "moe.combine": ("ref.k_order_combine", {}, {}),
    "moe.expert_mlp": ("ref.experts", {}, {}),
    "moe.route_mechanics": ("ref.stable_topk_softmax", {}, {}),
    "moe.route_score": ("ref.router_gemm_fp32", {}, {}),
    "moe.shared_expert": ("ref.shared", {}, {}),
    "norms.gated_out": ("ref.gated_rms_zero_centered", {}, {"convention": "gated_rms_zero_centered"}),
    "norms.qk": ("ref.qk_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "norms.rms.final": ("ref.rms_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "norms.rms.pre_attn": ("ref.rms_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "norms.rms.pre_mlp": ("ref.rms_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "residual.add.attn": ("ref.add", {}, {}),
    "residual.add.mlp": ("ref.add", {}, {}),
    "rope.apply": ("ref.rope", {}, {}),
}

# Exact constructor-input keys present only in tree records. Shared values must match;
# table-only keys refuse.
TREE_ONLY_INPUTS: dict[str, tuple[str, ...]] = {
    "attention.core.gqa": ("head_dim", "scale"),
    "attention.gate": ("gate",),
    "collectives.row_parallel": ("tp",),
    "embed.lookup": ("tp",),
    "logprobs.head": ("boundary_out_dtype", "tp"),
    "moe.combine": ("top_k",),
    "moe.expert_mlp": ("act", "leaf_dtype", "leaves"),
    "moe.route_mechanics": ("routed_scale", "routing", "top_k"),
    "moe.route_score": ("routing",),
    "moe.shared_expert": ("gated",),
    "norms.gated_out": ("eps",),
    "norms.qk": ("eps",),
    "norms.rms.final": ("eps",),
    "norms.rms.pre_attn": ("eps",),
    "norms.rms.pre_mlp": ("eps",),
    "rope.apply": ("rotary_dim", "style", "theta"),
}


def composition_table(composition=COMPOSITION) -> OpTable:
    """``composition`` as the ``OpTable`` a host would assemble to state it."""
    return OpTable(
        {
            op: OpBinding(_uncalled, impl, owns=dict(owns), pins=dict(pins))
            for op, (impl, owns, pins) in composition.items()
        }
    )


def assert_states_the_same_composition(model, table: OpTable, *, tree_only, registry=None, provider=None) -> dict:
    """Compare compositions and return tree-only input keys. Reference tables require
    REFERENCE_PROVIDER; accelerator tables must use TABLE_PROVIDER so undeclared kernels refuse.
    """
    registry = registry or build_registry()
    tree = execution_view(records_from_tree(model), registry)
    stated = execution_view(records_from_table(table, provider=provider or REFERENCE_PROVIDER), registry)

    # Require both compositions to be nonempty before comparing set differences.
    assert tree, "the placed tree folded to no ops at all; there is nothing here to prove equal"
    assert stated, "the table folded to no ops at all; there is nothing here to prove equal"

    assert set(tree) == set(stated), (
        f"the tree and the table do not run the same ops: tree only {sorted(set(tree) - set(stated))}, "
        f"table only {sorted(set(stated) - set(tree))}"
    )
    assert {op: e["twin_class"] for op, e in tree.items()} == {op: e["twin_class"] for op, e in stated.items()}

    extra: dict[str, tuple[str, ...]] = {}
    for op in sorted(tree):
        held, says = tree[op]["inputs"], stated[op]["inputs"]
        table_only = sorted(set(says) - set(held))
        assert not table_only, f"{op}: the table states inputs the tree does not hold: {table_only}"
        differing = sorted(k for k in set(says) & set(held) if says[k] != held[k])
        assert not differing, f"{op}: the two sides disagree about {differing} ({says} vs {held})"
        if set(held) - set(says):
            extra[op] = tuple(sorted(set(held) - set(says)))
    assert extra == dict(tree_only), (
        f"the legitimate difference is not the set this proof states:\n  proved: {extra}\n  stated: {dict(tree_only)}"
    )
    return extra


def test_the_tree_and_the_table_state_the_same_composition():
    """The whole claim, on the Qwen3.5-35B experimental model, TP=1 trainer, on a CPU host."""
    model = placed_model()
    extra = assert_states_the_same_composition(model, composition_table(), tree_only=TREE_ONLY_INPUTS)
    assert set(extra) < set(COMPOSITION)
    print(f"\n  {len(COMPOSITION)} ops, same twin class on both sides, no differing input value.")
    print("  tree-only input keys (caller arguments a table has no site to have received):")
    for op, keys in sorted(extra.items()):
        print(f"    {op:26s} +{list(keys)}")


def test_the_tree_says_where_and_the_table_cannot():
    """The half of the diagnosis that motivates the tree adapter at all."""
    from isoexec.tests.incumbent.checks import per_site_digests

    registry = build_registry()
    sites = per_site_digests(records_from_tree(placed_model()), registry)
    stated = records_from_table(composition_table(), provider=REFERENCE_PROVIDER)
    assert set(per_site_digests(stated, registry)) == {"*"}
    assert len(sites) == len(resolved_ops(placed_model())) == 23
    assert "lm.layers.0.mixer" in sites and "lm.head" in sites
    assert sites["lm.layers.0.mixer"] == sites["lm.layers.1.mixer"] != sites["lm.layers.3.mixer"]


def test_the_seam_a_placement_does_not_need_is_recorded_and_stays_out_of_the_digest():
    """``impl="none"`` is a statement, not an absence -- and the scope rule is what makes the
    qualified trainer/engine pair equal, not a collision between "moved nothing" and "moved bytes"."""
    from isoexec.tests.incumbent.checks import NO_MOVEMENT, PLACEMENT_SCOPED

    records = records_from_tree(placed_model())
    identities = {r.op for r in records if r.impl == NO_MOVEMENT}
    assert identities == {
        "collectives.tp_copy",
        "collectives.all_gather",
        "collectives.sp_gather",
        "collectives.sp_scatter",
        # At cp=1 the context-parallel slot explicitly records an identity gather.
        "collectives.cp_gather",
    }
    assert identities <= PLACEMENT_SCOPED
    view = execution_view(records, build_registry())
    assert view, "the records folded to no ops; 'these are out of the view' would be vacuous"
    assert not identities & set(view)


def test_the_impl_id_none_is_the_same_string_the_nn_tier_records():
    """``checks/`` restates the constant rather than importing ``nn`` (see the module docstring of
    ``checks/execution.py``), so the two spellings are pinned against each other here."""
    from isoexec.checks import execution
    from isoexec.nn import _seams, _slots

    assert execution.NO_MOVEMENT == _seams.NO_MOVEMENT
    assert execution.COLLECTIVES_PROVIDER == _seams.PROVIDER
    assert execution.TEST_PROVIDER == _slots.TEST_PROVIDER
    from isoexec.nn import verify_placed

    model = placed_model()
    assert any(verify_placed(model).values())
    assert not any(verify_placed(model, required_only=True).values())


# what the fold must refuse


def _site(model, path: str):
    """The component at ``path``, addressed the way a refusal names it."""
    return model.get_submodule(path)


def test_an_owned_impl_the_registry_lacks_refuses_and_names_the_site():
    """One site's stage claims to compute an op with an impl nothing declares."""
    model = placed_model()
    mixer = _site(model, "lm.layers.0.mixer")
    core = mixer.slots.resolved()["core"]
    # Use kernel provenance: undeclared reference implementations are intentionally admitted.
    owned = {
        "gdn.core": "native_fused_sigmoid",
        "gdn.gating": "native_fused_sigmoid",
        "gdn.l2norm": "no_such_l2",
    }
    mixer.slots.core = dataclasses.replace(core, impl="native_fused_sigmoid", version=1, provider="ops.gdn_sm90", owns=owned)
    with pytest.raises(UnregisteredImpl) as exc:
        execution_view(records_from_tree(model), build_registry())
    assert "lm.layers.0.mixer" in str(exc.value) and "no_such_l2" in str(exc.value)


def test_two_sites_can_bind_different_numerical_settings():
    from isoexec.checks.execution import execution_view as site_view
    model = placed_model()
    norm = _site(model, "lm.layers.3.pre_attn_norm")
    resolved = norm.slots.resolved()["norm"]
    norm.slots.norm = dataclasses.replace(resolved, inputs={**resolved.inputs, "eps": 1e-05})
    view = site_view(records_from_tree(model), build_registry())["norms.rms.pre_attn"]
    assert view["lm.layers.0.pre_attn_norm"] != view["lm.layers.3.pre_attn_norm"]


def test_a_test_provider_record_anywhere_refuses():
    """``OpSlots`` stamps ``provider="test"`` on a slot filled with a bare callable. A substitution
    is visible for exactly this reason, and here the visibility becomes the refusal."""
    model = placed_model()
    _site(model, "lm.layers.3.mixer").slots.core = lambda *a, **k: None
    with pytest.raises(SubstitutedImpl) as exc:
        execution_view(records_from_tree(model), build_registry())
    assert "lm.layers.3.mixer" in str(exc.value) and "'test'" in str(exc.value)


def test_a_slot_still_waiting_on_attach_core_refuses_at_fold_time():
    """Execution validation rejects engine slots whose cores have not been attached."""
    from isoexec.nn import verify_placed

    model = placed_model(side="engine")
    waiting = verify_placed(model)
    assert waiting["lm.layers.0.mixer"]["core"].startswith("the engine adapter calls attach_core")
    assert waiting["lm.layers.3.mixer"]["core"].startswith("the engine adapter calls attach_core")
    with pytest.raises(UnfilledSlot) as exc:
        records_from_tree(model)
    message = str(exc.value)
    assert "attach_core" in message and "lm.layers.0.mixer." in message


def test_a_settled_slot_is_not_a_refusal():
    """Configuration-disabled slots contribute no operation."""
    from isoexec.nn import verify_placed

    model = placed_model()
    waiting = {s: v for s, v in verify_placed(model).items() if v}
    assert {slot for slots in waiting.values() for slot in slots} == {"shared_row_parallel"}
    assert records_from_tree(model)


# the two sequence-parallel seam op ids


def _seam(op: str, impl: str, **inputs):
    from isoexec.tests.incumbent.checks import COLLECTIVES_PROVIDER, Record

    return Record("lm.layers.0.mlp", op, impl, None, COLLECTIVES_PROVIDER, inputs)


def test_the_two_sequence_parallel_seams_are_now_declared_and_judged_normally():
    """Sequence-parallel seams require registry declarations like other operations."""
    from isoexec.tests.incumbent.checks import check_inputs, execution_view, per_op_digests

    registry = build_registry()
    for op, impl in (
        ("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd"),
        ("collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd"),
    ):
        assert registry.has_op(op), f"{op} is no longer declared"
        assert impl in registry.get_op(op).impls, f"{op} no longer declares {impl}"
        assert set(registry.get_op(op).impls[impl].inputs) == {"tp"}
    records = [
        _seam("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd", tp=2, sp=True, rank=0),
        _seam("collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd", tp=2, sp=True, rank=0),
    ]
    check_inputs(records, registry)
    assert execution_view(records, registry) == {}
    assert per_op_digests(records, registry) == {}


def test_a_declared_seam_that_skips_its_declared_input_now_refuses():
    """What the declaration BOUGHT. Under the interim a seam record carried whatever the caller
    passed and nothing judged it; the declaration makes ``tp`` a decision the host owes."""
    from isoexec.tests.incumbent.checks import MissingInput, check_inputs

    with pytest.raises(MissingInput) as exc:
        check_inputs([_seam("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd", sp=True)], build_registry())
    assert "collectives.sp_gather" in str(exc.value) and "'tp'" in str(exc.value)


def test_a_third_undeclared_collective_still_refuses():
    """The allowance is a closed set of op ids, not a licence for the provider."""
    record = _seam("collectives.sp_transpose", "invented_here", tp=2)
    with pytest.raises(UnregisteredImpl) as exc:
        execution_view([record], build_registry())
    assert "lm.layers.0.mlp" in str(exc.value) and "collectives.sp_transpose" in str(exc.value)


def test_an_identity_seam_on_an_op_that_is_not_placement_scoped_is_a_class_of_one():
    """Identity bindings get a distinct singleton class and cannot compare equal to kernels."""
    from isoexec.tests.incumbent.checks import COLLECTIVES_PROVIDER, NO_MOVEMENT, PLACEMENT_SCOPED, Record

    op = "collectives.row_parallel"
    assert op not in PLACEMENT_SCOPED
    record = Record("lm.layers.0.mlp", op, NO_MOVEMENT, None, COLLECTIVES_PROVIDER, {"tp": 1})
    view = execution_view([record], build_registry())
    assert view == {op: {"twin_class": "collectives.row_parallel:none", "inputs": {"tp": 1}}}
    assert view[op]["twin_class"] != "collectives.row_parallel.pik_tree"


def test_a_slot_and_a_fused_stage_naming_one_op_state_it_once_with_the_inputs():
    """A slot also named by a fused stage emits one record with its original inputs."""
    records = [r for r in records_from_tree(placed_model()) if r.op == "norms.qk"]
    assert len(records) == 1
    assert records[0].site == "lm.layers.3.mixer"
    assert dict(records[0].inputs) == {"eps": 1e-06, "convention": "rms_zero_centered"}
    stage = placed_model().get_submodule("lm.layers.3.mixer").slots.resolved()["qk_rope"]
    assert stage.owns["norms.qk"] == records[0].impl == "ref.qk_zero_centered"


def test_a_stage_that_names_a_different_impl_for_a_slot_of_the_same_site_refuses():
    """The other half: two statements about one op at one site must agree, or the site does not
    have one answer to give."""
    model = placed_model()
    mixer = model.get_submodule("lm.layers.3.mixer")
    stage = mixer.slots.resolved()["qk_rope"]
    mixer.slots.qk_rope = dataclasses.replace(stage, owns={**stage.owns, "norms.qk": "ref.qk_plain"})
    with pytest.raises(Refusal) as exc:
        records_from_tree(model)
    assert "lm.layers.3.mixer" in str(exc.value) and "one site computes one op one way" in str(exc.value)
