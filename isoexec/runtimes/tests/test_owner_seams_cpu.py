"""L0 (CPU): ``sharded_op_table`` defers both MoE fc2 cross-rank trees to an owner-capable combine.

The engine table (``wrapper.engine_op_table``) binds ``moe.combine`` to a callable exposing
the ``owner_group`` seam; at ETP>1 / EP=1 the placement transform must then (a) hand the group to
the combine, (b) return the expert region's rows UNREDUCED with the deferred tree attached, and (c)
hand the shared expert the partial-only ``row_parallel`` -- every impl id unchanged, every move a
pin. The trainer table's eager combine has no such seam and keeps the in-place trees.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from isoexec.core.bindings import OpBinding
from isoexec.ops.moe.carriers import ExpertOutputs
from isoexec.ops.moe.carriers import RoutingResult
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.runtimes.eager.host import trainer_op_table
from isoexec.runtimes.vllm.wrapper import (
    engine_op_table,
)
from isoexec.schema import (
    Axis,
    Placement,
)


def _placement(tp, group=None):
    one = Axis(1, 0, None)
    t = Axis(tp, 0, group if tp > 1 else None)
    return Placement(tp=t, ep=one, dp=one, pp=one, etp=t, cp=one, side="engine", leaves=8, leaf_dtype="bf16")


def _tables():
    cfg = tiny_configs()["tiny_moe"]
    base = trainer_op_table(cfg)
    return base, engine_op_table(cfg, base)


def test_engine_table_at_tp2_defers_both_trees_to_the_combine():
    _base, eng = _tables()
    pl = _placement(2, group=object())
    facts = P.validate_placement(pl, eng)
    assert P.combine_owns_reductions(eng, P.expert_parallel(pl))
    sharded = P.sharded_op_table(eng, pl, facts)
    c = sharded["moe.combine"]
    assert c.impl_id == "pik_leaf_tree" and c.pins["tree_site"] == "owner_combine" and c.pins["etp"] == 2
    assert c.pins["seams"] == (P.SEAM_OWNER_GROUP,)
    # The combine's order and accumulator are the kernel's, implied by the impl id, so the seam
    # adds its keys to a binding that restates neither.
    assert "order" not in c.pins and "accum" not in c.pins
    e = sharded["moe.expert_mlp"]
    assert e.impl_id == eng["moe.expert_mlp"].impl_id and e.pins["cross_rank_tree"] == "owner_combine"
    assert e.pins["fc2_leaves_local"] == 4 and e.pins["etp"] == 2  # G=8 leaves, 4 per rank at TP=2
    s = sharded["moe.shared_expert"]
    assert s.impl_id == "eager" and s.pins["fc2_tree"] == "owner_combine" and s.pins["seams"] == (P.SEAM_ROW_PARALLEL,)
    # the collectives are still bound as their own regions (the dense sites keep the in-place tree)
    assert sharded["collectives.row_parallel"].impl_id == "pik_tree"
    assert sharded["collectives.tree_all_reduce"].impl_id == "pik_tree"


def test_trainer_table_at_tp2_keeps_the_in_place_trees():
    base, _ = _tables()
    pl = _placement(2, group=object())
    facts = P.validate_placement(pl, base)
    assert not P.combine_owns_reductions(base, P.expert_parallel(pl))
    sharded = P.sharded_op_table(base, pl, facts)
    assert sharded["moe.combine"] is base["moe.combine"]
    assert "cross_rank_tree" not in sharded["moe.expert_mlp"].pins
    assert "fc2_tree" not in sharded["moe.shared_expert"].pins
    assert not getattr(sharded["moe.shared_expert"].fn, "partial_only", False)


def test_tp1_is_the_identity_for_both_tables():
    base, eng = _tables()
    pl = _placement(1)
    for t in (base, eng):
        assert P.sharded_op_table(t, pl, P.validate_placement(pl, t)) is t
    assert not P.combine_owns_reductions(eng, P.expert_parallel(pl))


def test_half_a_seam_is_refused_at_shard_time():
    base, eng = _tables()
    # an owner-capable combine next to a shared expert that cannot hand back a partial
    broken = eng.with_entries({"moe.shared_expert": base["moe.shared_expert"]})
    pl = _placement(2, group=object())
    with pytest.raises(P.ShardError, match="SharedExpertPartial"):
        P.sharded_op_table(broken, pl, P.validate_placement(pl, broken))


def test_deferred_expert_reduce_returns_the_partial_with_its_tree_attached():
    def fake_experts(x, routing, gate_up, down, *, n_leaves=8):
        return ExpertOutputs(rows=torch.full((4, 8), float(n_leaves)), layout="permuted", routing=routing, extra="perm")

    base = OpBinding(fake_experts, "fused", pins={"leaves": 8})
    xp = P.ExpertParallel(ep=1, ep_rank=0, etp=2, etp_rank=0, group=object())
    routing = RoutingResult(indices=torch.zeros(2, 2, dtype=torch.long), probs=torch.ones(2, 2), scores_full=None)
    deferred = P.make_expert_reduce(base, xp, 8, deferred=True)
    out = deferred.fn(None, routing, None, None)
    assert out.layout == "permuted_partial" and callable(out.reduce) and out.extra == "perm"
    assert float(out.rows[0, 0]) == 4.0  # the n_leaves seam reached the binding: G // ETP
    assert deferred.impl_id == "fused" and deferred.pins["cross_rank_tree"] == "owner_combine"
    in_place = P.make_expert_reduce(base, xp, 8)
    assert "cross_rank_tree" not in in_place.pins and in_place.fn.__name__ == "expert_mlp_etp2"


def test_partial_row_parallel_seam_shape():
    rp = P.make_row_parallel_partial(_placement(2, group=object()))
    assert rp.partial_only and callable(rp.finish) and callable(rp.wire_dtype)
    assert "out" in inspect.signature(rp).parameters
    with pytest.raises(P.ShardError, match="group is None"):
        P.make_row_parallel_partial(_placement(2, group=None))


def test_nondeferred_expert_rows_survive_next_borrowed_pool_reduce(monkeypatch):
    from isoexec.ops.moe import moe_batch_invariant

    pool = torch.empty(4, 8)

    class BorrowedReduction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, group):
            pool.copy_(value * 2)
            return pool.view_as(value)

        @staticmethod
        def backward(ctx, grad):
            return grad * 2, None

    monkeypatch.setattr(moe_batch_invariant, "_PikTreeAllReduce", BorrowedReduction)

    def experts(x, routing, gate_up, down, *, n_leaves):
        return ExpertOutputs(rows=x, layout="permuted", routing=routing, extra=None)

    xp = P.ExpertParallel(ep=1, ep_rank=0, etp=2, etp_rank=0, group=object())
    binding = P.make_expert_reduce(OpBinding(experts, "cuda_wgmma_v1"), xp, 8)
    value = torch.arange(32, dtype=torch.float32).reshape(4, 8).requires_grad_()
    out = binding.fn(value, None, None, None)
    # Model the subsequent shared-expert reduction reusing the same output pool.
    BorrowedReduction.apply(torch.full_like(value, -7), xp.group)
    assert torch.equal(out.rows, value.detach() * 2)
    out.rows.sum().backward()
    assert torch.equal(value.grad, torch.full_like(value, 2))
