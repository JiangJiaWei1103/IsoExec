"""Check engagement declarations and refusal of bound implementations with no observed serves."""

from __future__ import annotations

import pytest
from dataclasses import replace
from pathlib import Path
from typing import Any

from isoexec.checks import Refusal
from isoexec.checks import engagement as eng
from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.core.registry_build import build_registry
from isoexec.tests.incumbent.checks import records_from_table


def _fn(x, *a, **k):
    return x


def test_every_census_entry_names_a_registered_op_and_impl():
    registry = build_registry()
    declared = {(op, impl) for op, spec in registry.ops.items() for impl in spec.impls}
    from isoexec.ops.moe.moe_sm100.spec import IMPLS
    declared.update((impl.op, impl.impl_id) for impl in IMPLS)
    assert eng.CENSUS, "the census is empty; this proof has no subject"
    for op_id, impl_id in eng.CENSUS:
        assert (op_id, impl_id) in declared, (op_id, impl_id)


def test_the_decliners_are_all_covered_or_explained():
    """One entry per impl that can serve a call and decline it silently (design 00 section 2.8) --
    with a reason for each active implementation that has no usable counter."""
    assert set(eng.CENSUS) == {
        # The SM90 log-softmax adapters decline (unsupported vocabulary or layout -> None, caller keeps
        # the incumbent), so they owe an engagement proof.
        ("logprobs.log_softmax", "sm90_online_leaf8_v1"),
        ("moe.route_mechanics", "fused_o2"),
        # Each weighting recipe has its own counter across internal geometry paths.
        ("moe.expert_mlp", "cuda_wgmma_v1"),
        ("moe.expert_mlp", "cuda_wgmma_after_fc2_v1"),
        ("moe.expert_mlp", "sm100_tcgen05_after_fc2_v1"),
        ("gdn.core", "cuda_cpr_v1"),
        ("mm", "cublaslt_pinned"),
    }
    assert set(eng.NOT_CENSUSED) == {
        ("moe.combine", "pik_leaf_tree"),
        ("collectives.row_parallel", "pik_tree"),
    }
    assert not (set(eng.CENSUS) & set(eng.NOT_CENSUSED))
    for key, reason in eng.NOT_CENSUSED.items():
        assert len(reason) > 40, key


def test_expert_weighting_orders_have_independent_engagement(monkeypatch):
    from isoexec.ops import moe

    counts = {"forward": 5, "after_fc2_forward": 0}
    monkeypatch.setattr(moe, "stats", lambda: counts)
    assert eng.CENSUS[("moe.expert_mlp", "cuda_wgmma_v1")]()["served"] == 5
    assert eng.CENSUS[("moe.expert_mlp", "cuda_wgmma_after_fc2_v1")]()["served"] == 0
    counts["after_fc2_forward"] = 2
    assert eng.CENSUS[("moe.expert_mlp", "cuda_wgmma_v1")]()["served"] == 3
    assert eng.CENSUS[("moe.expert_mlp", "cuda_wgmma_after_fc2_v1")]()["served"] == 2


def test_sm100_after_fc2_engagement_uses_its_own_provider(monkeypatch):
    from isoexec.ops.moe.moe_sm100 import integration

    counts = {"forward": 8, "after_fc2_forward": 0}
    monkeypatch.setattr(integration, "stats", lambda: counts)
    census = eng.CENSUS[("moe.expert_mlp", "sm100_tcgen05_after_fc2_v1")]
    assert census()["served"] == 0
    counts["after_fc2_forward"] = 3
    assert census()["served"] == 3


def test_an_op_this_config_never_reaches_owes_nothing():
    """The 9B is DENSE and its table still carries `moe.expert_mlp:cuda_wgmma_v1`, because a host's op table
    is the whole family's op set while `schema.region_ids_used(cfg)` is what THIS config resolves.
    Measured on gate_vllm_engine 9B, 2026-09-07: refusing there refused a green engine for a kernel the model
    has no layer for."""
    reached = frozenset({"logprobs.log_softmax"})
    assert not eng.owes_engagement("moe.expert_mlp", "cuda_wgmma_v1", None, reached)
    assert eng.owes_engagement("logprobs.log_softmax", "sm90_online_leaf8_v1", None, reached)
    table = OpTable(
        {
            "logprobs.log_softmax": OpBinding(_fn, "sm90_online_leaf8_v1"),
            "moe.expert_mlp": OpBinding(_fn, "cuda_wgmma_v1"),
        }
    )
    counts = eng.check_engagement(
        records_from_table(table), side="engine", since={"logprobs.log_softmax:sm90_online_leaf8_v1": -1}, reached=reached
    )
    assert counts["moe.expert_mlp:cuda_wgmma_v1"]["owed"] is False


def test_current_census_entries_require_engagement_at_every_degree():
    for op, impl in eng.CENSUS:
        for tp in (1, 4):
            assert eng.owes_engagement(op, impl, {"tp": tp})


def test_the_row_parallel_leaf_tree_is_not_topology_conditional():
    """The row-parallel leaf reduction runs at TP=1 and still requires a serve."""
    assert eng.owes_engagement("collectives.row_parallel", "pik_tree", {"tp": 1})
    assert eng.owes_engagement("collectives.row_parallel", "pik_tree", {"tp": 8})


def test_an_unbound_impl_owes_nothing():
    table = OpTable({"mm": OpBinding(_fn, "triton_batch_invariant")})
    assert eng.engagement(records_from_table(table)) == {}
    assert eng.check_engagement(records_from_table(table), side="trainer") == {}


def test_a_bound_impl_that_served_zero_calls_refuses(monkeypatch):
    table = OpTable({"logprobs.log_softmax": OpBinding(_fn, "sm90_online_leaf8_v1")})
    monkeypatch.setitem(eng.CENSUS, ("logprobs.log_softmax", "sm90_online_leaf8_v1"), lambda: {"calls": 9, "served": 0})
    with pytest.raises(Refusal, match=r"engagement\.logprobs\.log_softmax:sm90_online_leaf8_v1: the trainer"):
        eng.check_engagement(records_from_table(table), side="trainer")


def test_a_bound_impl_that_served_passes_and_returns_the_census(monkeypatch):
    table = OpTable({"logprobs.log_softmax": OpBinding(_fn, "sm90_online_leaf8_v1")})
    monkeypatch.setitem(eng.CENSUS, ("logprobs.log_softmax", "sm90_online_leaf8_v1"), lambda: {"served": 3})
    assert eng.check_engagement(records_from_table(table), side="engine") == {"logprobs.log_softmax:sm90_online_leaf8_v1": {"served": 3}}


def test_the_cublaslt_provider_now_has_a_counter():
    from isoexec.ops.mm.mm_cublaslt import cublaslt_census

    assert set(cublaslt_census()) == {"served", "declined"}


def test_generated_placed_stage_engagement_uses_actual_bindings_and_required_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from isoexec.checks.execution import UnfilledSlot, records_from_tree
    from isoexec.model.v2.prepare import materialize_stage
    from isoexec.model.v2.runtime import RuntimeStage
    from isoexec.model.v2.tests.test_capture_cpu import example_inputs
    from isoexec.model.v2.tests.test_prepare_cpu import _fixture
    from isoexec.nn import Component
    from isoexec.ops import table as operations
    from isoexec.runtimes.parallel import trivial_placement

    counts = {"served": 0}
    reference = operations.reference_binding

    def counted_reference(op: str, **kwargs: Any):
        binding = reference(op, **kwargs)
        if op != "mm":
            return binding

        def counted(*args: Any, **kwargs: Any):
            result = binding.fn(*args, **kwargs)
            counts["served"] += 1  # Count completed calls to the actual reference.
            return result

        return replace(binding, fn=counted)

    monkeypatch.setattr(operations, "reference_binding", counted_reference)
    _, preparation, (stage,), checkpoint, _ = _fixture(tmp_path, ((0, 2),))
    prepared = materialize_stage(stage, preparation, trivial_placement(), device="cpu",
                                 checkpoint=checkpoint, op_table=operations.OpTable(mode="reference"))
    runtime = RuntimeStage(prepared).admit()
    records = records_from_tree(runtime.module)
    key, = {(record.op, record.impl) for record in records if record.op == "mm" and not record.owned}
    monkeypatch.setitem(eng.CENSUS, key, lambda: dict(counts))
    floor = eng.baseline(runtime.module)
    with pytest.raises(Refusal, match="served 0 calls since install"):
        eng.check_engagement(runtime.module, side="engine", since=floor)
    ids, seq = example_inputs()
    assert torch.isfinite(runtime.run({"input_ids": ids, "seq": seq})).all()
    assert counts["served"] > 0
    measured = eng.check_engagement(runtime.module, side="engine", since=floor)
    assert measured == eng.check_engagement(records, side="engine", since=floor)
    with pytest.raises(Refusal, match="served 0 calls since install"):
        eng.check_engagement(runtime.module, side="engine", since=eng.baseline(runtime.module))

    component = next(module for module in runtime.module.modules()
                     if isinstance(module, Component) and "mm" in module.slots)
    component.slots.declare_unbound("mm", "attach the required test operation")
    with pytest.raises(UnfilledSlot, match="still unbound"):
        eng.check_engagement(runtime.module, side="engine", since=floor)
