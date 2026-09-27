"""L0 (CPU) -- check 6: the engagement census.

The census probes themselves need kernels and a GPU; what is checkable here is the table (every
entry names a real op/impl pair and a callable) and the judgement (a bound impl reporting zero
serves refuses, naming the pair and the side).
"""

from __future__ import annotations

import pytest

from isoexec.checks import Refusal
from isoexec.checks import engagement as eng
from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.core.registry_build import build_registry
from isoexec.tests.incumbent.checks import records_from_table


def _fn(x, *a, **k):
    return x


def test_every_census_entry_names_a_registered_op_and_impl():
    registry = build_registry()
    assert eng.CENSUS, "the census is empty; this proof has no subject"
    for op_id, impl_id in eng.CENSUS:
        assert registry.has_op(op_id), op_id
        assert impl_id in registry.get_op(op_id).impls, (op_id, impl_id)


def test_the_decliners_are_all_covered_or_explained():
    """One entry per impl that can serve a call and decline it silently (design 00 section 2.8) --
    and a WRITTEN reason for each of the plan's eight that has no usable counter."""
    assert set(eng.CENSUS) == {
        # The SM90 log-softmax adapters decline (unsupported vocabulary or layout -> None, caller keeps
        # the incumbent), so they owe an engagement proof.
        ("logprobs.log_softmax", "sm90_online_leaf8_v1"),
        ("moe.route_mechanics", "fused_o2"),
        # The two SM90 expert impls (plain and the trainer's EP>1 all-to-all wrapper) share one
        # counter: they are the same kernel, and moe_sm90 switches internal paths per geometry.
        ("moe.expert_mlp", "cuda_wgmma_v1"),
        ("moe.expert_mlp", "cuda_wgmma_v1_ep_owner_a2a"),
        ("collectives.tree_all_reduce", "pik_tree"),
        ("gdn.core", "native_fused_sigmoid"),
        ("gdn.core", "cuda_recurrence_v1"),
        ("mm", "cublaslt_pinned"),
    }
    assert set(eng.NOT_CENSUSED) == {
        ("moe.combine", "pik_leaf_tree"),
        ("collectives.row_parallel", "pik_tree"),
    }
    assert not (set(eng.CENSUS) & set(eng.NOT_CENSUSED))
    for key, reason in eng.NOT_CENSUSED.items():
        assert len(reason) > 40, key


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


def test_a_topology_conditional_entry_owes_nothing_at_degree_one():
    """An ACROSS-rank reduction bound at TP=1 has nothing to reduce across; refusing it refused
    every single-GPU gate (measured 2026-09-07, gate_vllm_engine tiny and endurance)."""
    assert not eng.owes_engagement("collectives.tree_all_reduce", "pik_tree", {"tp": 1})
    assert eng.owes_engagement("collectives.tree_all_reduce", "pik_tree", {"tp": 4})
    assert eng.owes_engagement("logprobs.log_softmax", "sm90_online_leaf8_v1", {"tp": 1})


def test_the_row_parallel_leaf_tree_is_not_topology_conditional():
    """It runs at TP=1 -- the leaf tree is the whole reduction there, not a cross-rank fold.

    The exemption that used to sit here waived the one kernel a single-GPU gate MOST needs to have
    witnessed: `mm` and the leaf tree differ in 41% of bf16 elements at the 9B o_proj, so a
    row_parallel that never served is a silently different composition, not an idle collective.
    """
    assert ("collectives.row_parallel", "pik_tree") not in eng.TOPOLOGY_CONDITIONAL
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
