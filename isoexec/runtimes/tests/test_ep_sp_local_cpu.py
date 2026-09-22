"""Real Gloo EP/SP wires preserve MoE outputs and parameter-gradient ownership.

Compare the existing replicated-output graph with the local-output graph using
nonzero, rank-distinct loss gradients, including an expert owner with no routes.
Only the small expert/router/shared arithmetic is a CPU reference binding.
"""
from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from isoexec.common.bindings import OpBinding, identity
from isoexec.common.moe.layer import ExpertOutputs, MoE
from isoexec.common.moe.routing import RoutingResult
from isoexec.ops.collectives.tp_bytes import make_seq_all_gather_replicated, make_seq_scatter
from isoexec.runtimes import parallel as P
from isoexec.schema import Axis, Placement

WORLD, EXPERTS, H, I, K, T = 2, 4, 3, 4, 2, 6


def _experts(x, routing, gate_up, down):
    order = routing.indices.flatten().argsort(stable=True)
    expert = routing.indices.flatten()[order].long()
    token = order // routing.indices.shape[1]
    gate, up = torch.bmm(gate_up[expert], x[token].unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
    hidden = F.silu(gate) * up * routing.probs.flatten()[order, None]
    rows = torch.bmm(down[expert], hidden.unsqueeze(-1)).squeeze(-1)
    return ExpertOutputs(rows=rows, layout="permuted", routing=routing, extra=token)


def _combine(routed, shared):
    assert shared is None
    return torch.stack([
        routed.rows[routed.extra == token].sum(dim=0)
        for token in range(routed.routing.indices.shape[0])
    ])


def _bits(x):
    return x.detach().contiguous().view(torch.uint8)


def _worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=store, rank=rank, world_size=WORLD, timeout=timedelta(seconds=30)
    )
    try:
        one = Axis(1, 0, None)
        group = Axis(WORLD, rank, dist.group.WORLD)
        mine = slice(rank * (T // WORLD), (rank + 1) * (T // WORLD))
        held = slice(rank * (EXPERTS // WORLD), (rank + 1) * (EXPERTS // WORLD))
        for routing_case in ("owner0", "both"):
            for shared_dtype in (None, torch.bfloat16, torch.float32):
                gen = torch.Generator().manual_seed(913)
                full_x = torch.randn(T, H, generator=gen)
                values = {
                    "router": torch.randn(EXPERTS, H, generator=gen) * 0.2,
                    "gate_up": torch.randn(EXPERTS, 2 * I, H, generator=gen) * 0.2,
                    "down": torch.randn(EXPERTS, H, I, generator=gen) * 0.2,
                    "shared": torch.randn(H, H, generator=gen) * 0.2,
                    "shared_gate": torch.randn(1, H, generator=gen) * 0.2,
                }
                coeff = torch.randn(T, H, generator=gen)
                indices = torch.tensor([1, 0] if routing_case == "owner0" else [3, 0], dtype=torch.int32)
                indices = indices.expand(T, K).clone()
                results = []
                for sp in (False, True):
                    placement = Placement(tp=group, ep=group, dp=one, pp=one, etp=one, cp=one,
                                          side="trainer", leaves=8, sp=sp)
                    xp = P.expert_parallel(placement)
                    params = {key: (value[held] if key in ("gate_up", "down") else value)
                              .clone().requires_grad_() for key, value in values.items()}
                    dispatch = P.make_expert_parallel(OpBinding(_experts, "cpu_bmm"), xp,
                                                      _combine, placement).fn
                    seen = []

                    def expert_mlp(*args):
                        result = dispatch(*args)
                        seen.append(result)
                        return result

                    def select(scores, spec, want):
                        probs = scores.softmax(-1).gather(1, indices.long())
                        return RoutingResult(indices, probs, scores if want else None)

                    def shared_expert(x, gate, up, down, expert_gate):
                        # Includes a replicated gate-weight gradient, not just a shared-output leaf.
                        return ((x @ gate.t()) * torch.sigmoid(x @ expert_gate.t())).to(shared_dtype)

                    block = SimpleNamespace(
                        spec=SimpleNamespace(routing="softmax_topk"), ns="test",
                        router=SimpleNamespace(weight=params["router"]),
                        route_score=lambda x, w: x @ w.t(), route_select=select,
                        expert_weight_views=lambda: (params["gate_up"], params["down"]),
                        expert_mlp=expert_mlp,
                        shared_expert=shared_expert if shared_dtype is not None else None,
                        shared=SimpleNamespace(gate=params["shared"], up=None, down=None,
                                               expert_gate=params["shared_gate"]),
                        combine=P.make_ep_combine(OpBinding(_combine, "cpu_combine"), xp).fn,
                        sp_gather=make_seq_all_gather_replicated(placement) if sp else identity,
                        sp_scatter=make_seq_scatter(placement) if sp else identity,
                    )
                    x = (full_x[mine] if sp else full_x).clone().requires_grad_()
                    aux = {}
                    output = MoE.forward(block, x, None, aux)
                    assert aux["test.mlp.router.scores_full"].shape == (T, EXPERTS)
                    assert seen[0].layout == ("combined_local" if sp else "combined")
                    if sp:
                        # The residual seam may write its input in place; no borrowed expert storage.
                        assert output.data_ptr() != seen[0].rows.data_ptr()
                        output.add_(0.125)
                        output.sub_(0.125)
                    # In-place roundoff above is deliberately excluded from the bitwise comparison.
                    pristine = MoE.forward(block, x, None)
                    (output * (coeff[mine] if sp else coeff)).sum().backward()
                    results.append((pristine.detach(), x.grad, {k: v.grad for k, v in params.items()}))
                before, after = results
                context = (rank, routing_case, shared_dtype)
                assert torch.equal(_bits(before[0][mine]), _bits(after[0])), context
                torch.testing.assert_close(after[1], before[1][mine], rtol=1e-5, atol=1e-7, msg=str(context))
                for key in params:
                    expected, actual = before[2][key], after[2][key]
                    if expected is None:
                        assert actual is None, (context, key)
                    else:
                        assert actual is not None, (context, key)
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7,
                                                   msg=str((context, key)))
                dist.barrier()
    finally:
        dist.destroy_process_group()


def test_ep_sp_local_outputs_and_gradients(tmp_path):
    ctx = mp.get_context("spawn")
    processes = [ctx.Process(target=_worker, args=(rank, (tmp_path / "store").as_uri()))
                 for rank in range(WORLD)]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 90
        for process in processes:
            process.join(timeout=max(0, deadline - time.monotonic()))
        assert not any(process.is_alive() for process in processes), "EP/SP backward timed out"
        assert [process.exitcode for process in processes] == [0] * WORLD
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)


def test_local_combine_rejects_broadcastable_full_shared_rows():
    routing = RoutingResult(torch.zeros(4, 1, dtype=torch.int32), torch.ones(4, 1), None)
    routed = ExpertOutputs(torch.zeros(1, H), "combined_local", routing)
    combine = P.make_ep_combine(OpBinding(_combine, "cpu_combine"), SimpleNamespace(ep=2)).fn
    # Broadcasting would silently turn a one-row local result into a full four-row stream.
    with pytest.raises(P.ShardError, match="same local row shape"):
        combine(routed, torch.ones(4, H))


def test_local_ep_rejects_unequal_slices_before_dispatch(monkeypatch):
    handle = object()
    two = Axis(2, 0, handle)
    one = Axis(1, 0, None)
    placement = Placement(tp=two, ep=two, dp=one, pp=one, etp=one, cp=one,
                          side="trainer", leaves=8, sp=True)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)

    def unexpected_collective(*args, **kwargs):
        raise AssertionError("Invalid SP geometry entered a collective")

    monkeypatch.setattr(dist, "all_to_all_single", unexpected_collective)
    dispatch = P.make_expert_parallel(OpBinding(_experts, "cpu_bmm"), P.expert_parallel(placement),
                                      _combine, placement).fn
    routing = RoutingResult(torch.zeros(3, K, dtype=torch.int32), torch.ones(3, K), None)
    with pytest.raises(P.ShardError, match="equal TP token slices"):
        dispatch(torch.zeros(3, H), routing, torch.zeros(2, 2 * I, H), torch.zeros(2, H, I))
