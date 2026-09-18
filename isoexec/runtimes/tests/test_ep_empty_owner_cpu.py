"""L1 (CPU, gloo): EP forward/backward with an empty expert owner or TP token shard.

The expert and combine bindings are plain torch on both sides of the comparison;
the dispatch, return and TP restoration are the real runtime wires.
"""

from __future__ import annotations

from datetime import timedelta
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from isoexec.common.bindings import OpBinding
from isoexec.common.moe.layer import ExpertOutputs
from isoexec.common.moe.routing import RoutingResult
from isoexec.runtimes import parallel as P
from isoexec.schema import Axis, Placement

WORLD, EXPERTS, H, I, K = 2, 4, 3, 4, 2


def _experts(x, routing, gate_up, down):
    # Stable expert order gives the EP=1 reference the same per-token fold order.
    order = routing.indices.flatten().argsort(stable=True)
    expert = routing.indices.flatten()[order].long()
    token = order // routing.indices.shape[1]
    gate, up = torch.bmm(gate_up[expert], x[token].unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
    hidden = F.silu(gate) * up * routing.probs.flatten()[order, None]
    rows = torch.bmm(down[expert], hidden.unsqueeze(-1)).squeeze(-1)
    return ExpertOutputs(rows=rows, layout="permuted", routing=routing, extra=token)


def _combine(routed, shared):
    assert shared is None
    # Each token's rows already arrive in ascending expert order on both paths.
    return torch.stack([
        routed.rows[routed.extra == t].sum(dim=0)
        for t in range(routed.routing.indices.shape[0])
    ])


def _worker(rank, store, tp, routing_case):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=store, rank=rank, world_size=WORLD, timeout=timedelta(seconds=20)
    )
    try:
        one = Axis(1, 0, None)
        group = Axis(WORLD, rank, dist.group.WORLD)
        placement = Placement(
            tp=group if tp > 1 else one, ep=group, dp=one if tp > 1 else group,
            pp=one, etp=one, cp=one, side="trainer", leaves=8,
        )
        # TP=1 ranks have different tokens; TP=2 replicates one token, leaving rank 0's shard empty.
        total = 6 if tp == 1 else 1
        mine = slice(rank * 3, (rank + 1) * 3) if tp == 1 else slice(None)
        gen = torch.Generator().manual_seed(23)
        full_x = torch.randn(total, H, generator=gen)
        full_p = torch.randn(total, K, generator=gen).softmax(-1)
        weights = [
            torch.randn(EXPERTS, 2 * I, H, generator=gen) * 0.2,
            torch.randn(EXPERTS, H, I, generator=gen) * 0.2,
        ]
        coeff = torch.randn(total, H, generator=gen)
        indices = torch.tensor([1, 0] if routing_case == "owner0" else [3, 0], dtype=torch.int32)
        indices = indices.expand(total, K).clone()

        ref_x, ref_p = full_x.clone().requires_grad_(), full_p.clone().requires_grad_()
        ref_weights = [w.clone().requires_grad_() for w in weights]
        ref = _combine(_experts(ref_x, RoutingResult(indices, ref_p, None), *ref_weights), None)
        (ref * coeff).sum().backward()

        x, probs = full_x[mine].clone().requires_grad_(), full_p[mine].clone().requires_grad_()
        held = slice(rank * (EXPERTS // WORLD), (rank + 1) * (EXPERTS // WORLD))
        local_weights = [w[held].clone().requires_grad_() for w in weights]
        dispatch = P.make_expert_parallel(
            OpBinding(_experts, "batched_bmm"), P.expert_parallel(placement), _combine, placement
        ).fn
        routing = RoutingResult(indices[mine], probs, None)
        got = dispatch(x, routing, *local_weights)
        torch.testing.assert_close(got.rows, ref.detach()[mine], rtol=1e-6, atol=1e-7)
        # Exercise the actual backward: a disconnected owner must fail, never be patched by a test leaf.
        (got.rows * coeff[mine]).sum().backward()
        assert x.grad is not None and probs.grad is not None
        torch.testing.assert_close(x.grad, ref_x.grad[mine], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(probs.grad, ref_p.grad[mine], rtol=1e-5, atol=1e-7)
        for local, reference in zip(local_weights, ref_weights):
            expected = reference.grad[held]
            if routing_case == "owner0" and rank == 1:
                assert torch.count_nonzero(expected) == 0
                assert local.grad is None or torch.count_nonzero(local.grad) == 0
            else:
                assert local.grad is not None and torch.count_nonzero(local.grad) > 0
                torch.testing.assert_close(local.grad, expected, rtol=1e-5, atol=1e-7)
        # A later collective also catches a backward exchange paired with the wrong peer operation.
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("routing_case", ["owner0", "both"])
@pytest.mark.parametrize("tp", [1, 2], ids=["distinct_tokens", "empty_tp_shard"])
def test_ep_forward_backward_matches_ep1(tmp_path, tp, routing_case):
    ctx = mp.get_context("spawn")
    store = (tmp_path / "store").as_uri()
    procs = [ctx.Process(target=_worker, args=(rank, store, tp, routing_case)) for rank in range(WORLD)]
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + 60
        for p in procs:
            p.join(timeout=max(0, deadline - time.monotonic()))
        assert not any(p.is_alive() for p in procs), "EP forward/backward timed out"
        assert [p.exitcode for p in procs] == [0] * WORLD
    finally:
        # A regression must not leave blocked workers behind after the timeout assertion.
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
