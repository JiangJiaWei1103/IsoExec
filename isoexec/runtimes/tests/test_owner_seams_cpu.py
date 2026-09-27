"""L0 (CPU): ``sharded_op_table``'s expert-region transform, and the trainer table's in-place trees.

WHAT THIS FILE LOST AND WHY

Its subject was the OWNER-CAPABLE combine: a ``moe.combine`` binding exposing the ``owner_group``
seam, so that at ETP>1 / EP=1 the transform hands it the group, returns the expert rows UNREDUCED
with the deferred tree attached, and gives the shared expert the partial-only ``row_parallel``. The
one binding that ever exposed that seam was the ENGINE's operator table, and an engine no longer
assembles one, so the four cases that built an engine table are gone from HERE. What remains is the
transform's own arithmetic (``make_expert_reduce``, ``make_row_parallel_partial``) plus the trainer
table keeping its in-place trees, which is the half a table can still state.

The layout itself did not go with them. It is the component tier's now: ``ops/moe/resolve.py``
selects the owner combine at ``side="engine"``, ``nn/moe.py::_combine_owns_reductions`` asks the
resolved callable the same ``owner_group`` question ``combine_owns_reductions`` asks a table, and
``nn/tests/test_moe_seams_cpu.py`` is where the component half is stated.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from isoexec.tests.incumbent.bindings import OpBinding
from isoexec.ops.moe.carriers import ExpertOutputs
from isoexec.ops.moe.carriers import RoutingResult
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.tests.incumbent.trainer_table import trainer_op_table
from isoexec.schema import (
    Axis,
    Placement,
)
from isoexec.tests.incumbent import shard as incumbent_shard
from isoexec.tests.incumbent import table as incumbent_table


def _placement(tp, group=None):
    one = Axis(1, 0, None)
    t = Axis(tp, 0, group if tp > 1 else None)
    return Placement(tp=t, ep=one, dp=one, pp=one, etp=t, cp=one, side="engine", leaves=8, leaf_dtype="bf16")


def _trainer_table():
    from dataclasses import replace
    from isoexec.schema import GDN

    cfg = tiny_configs()["tiny_moe"]
    # Binding metadata needs a width supported by the selected norm recipe.
    cfg = replace(cfg, layers=tuple(
        (replace(mixer, value_head_dim=128) if isinstance(mixer, GDN) else mixer, mlp)
        for mixer, mlp in cfg.layers
    ))
    return trainer_op_table(cfg)


def test_trainer_table_at_tp2_keeps_the_in_place_trees():
    base = _trainer_table()
    pl = _placement(2, group=object())
    facts = incumbent_shard.validate_placement(pl, base)
    assert not incumbent_table.combine_owns_reductions(base, P.expert_parallel(pl))
    sharded = incumbent_table.sharded_op_table(base, pl, facts)
    assert sharded["moe.combine"] is base["moe.combine"]
    assert "cross_rank_tree" not in sharded["moe.expert_mlp"].pins
    assert "fc2_tree" not in sharded["moe.shared_expert"].pins
    assert not getattr(sharded["moe.shared_expert"].fn, "partial_only", False)


def test_tp1_is_the_identity_for_the_table():
    base = _trainer_table()
    pl = _placement(1)
    assert incumbent_table.sharded_op_table(base, pl, incumbent_shard.validate_placement(pl, base)) is base
    assert not incumbent_table.combine_owns_reductions(base, P.expert_parallel(pl))


def test_deferred_expert_reduce_returns_the_partial_with_its_tree_attached():
    def fake_experts(x, routing, gate_up, down, *, n_leaves=8):
        return ExpertOutputs(rows=torch.full((4, 8), float(n_leaves)), layout="permuted", routing=routing, extra="perm")

    base = OpBinding(fake_experts, "fused", pins={"leaves": 8})
    xp = P.ExpertParallel(ep=1, ep_rank=0, etp=2, etp_rank=0, group=object())
    routing = RoutingResult(indices=torch.zeros(2, 2, dtype=torch.long), probs=torch.ones(2, 2), scores_full=None)
    deferred = incumbent_table.make_expert_reduce(base, xp, 8, deferred=True)
    out = deferred.fn(None, routing, None, None)
    assert out.layout == "permuted_partial" and callable(out.reduce) and out.extra == "perm"
    assert float(out.rows[0, 0]) == 4.0  # the n_leaves seam reached the binding: G // ETP
    assert deferred.impl_id == "fused" and deferred.pins["cross_rank_tree"] == "owner_combine"
    in_place = incumbent_table.make_expert_reduce(base, xp, 8)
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
    binding = incumbent_table.make_expert_reduce(OpBinding(experts, "cuda_wgmma_v1"), xp, 8)
    value = torch.arange(32, dtype=torch.float32).reshape(4, 8).requires_grad_()
    out = binding.fn(value, None, None, None)
    # Model the subsequent shared-expert reduction reusing the same output pool.
    BorrowedReduction.apply(torch.full_like(value, -7), xp.group)
    assert torch.equal(out.rows, value.detach() * 2)
    out.rows.sum().backward()
    assert torch.equal(value.grad, torch.full_like(value, 2))
