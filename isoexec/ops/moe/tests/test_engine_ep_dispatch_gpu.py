"""Engine EP preserves trainer dispatch bits through NCCL and CUDA graph replay."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _combine(routed, shared):
    rows = routed.rows[routed.combine_rows.long()]
    total = rows[:, 0].clone()
    for j in range(1, rows.shape[1]):
        total = total + rows[:, j]
    return total


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    from isoexec.ops.moe import expert_parallel as ep_ops
    from isoexec.ops.moe.carriers import RoutingResult
    from isoexec.ops.moe.moe_sm90.integration import expert_mlp
    from isoexec.schema import Axis, Placement

    group = dist.group.WORLD
    placement = Placement(tp=Axis(world, rank, group), ep=Axis(world, rank, group), dp=Axis(1, 0, None),
                          pp=Axis(1, 0, None), etp=Axis(1, 0, None), cp=Axis(1, 0, None), side="engine", leaves=8)
    for tokens, top_k in ((1, 2), (7, 2), (400, 8), (405, 8), (2048 * world, 8)):
        torch.manual_seed(882)
        x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16) * 0.1
        ids = torch.empty(tokens, top_k, device="cuda", dtype=torch.int32)
        probs = torch.empty(tokens, top_k, device="cuda")
        routing = RoutingResult(ids, probs, None)
        w1 = torch.randn(32, 256, 128, device="cuda", dtype=x.dtype) * 0.02
        w2 = torch.randn(32, 128, 128, device="cuda", dtype=x.dtype) * 0.02
        w1, w2 = w1.chunk(world)[rank].contiguous(), w2.chunk(world)[rank].contiguous()
        static = ep_ops.engine_expert_dispatch(expert_mlp, ep=world, ep_rank=rank, ep_group=group,
                                               combine=_combine, placement=placement)
        reference = ep_ops.expert_dispatch(expert_mlp, ep=world, ep_rank=rank, ep_group=group,
                                            combine=_combine, placement=placement)
        with torch.no_grad():
            before_skips = ep_ops.engine_ep_census_state()["input_exchange_skips"]
            ids.copy_(torch.arange(top_k, device="cuda", dtype=torch.int32).expand(tokens, -1))
            probs.fill_(0.5)
            for _ in range(3):
                static(x, routing, w1, w2, weight_after_fc2=True)
            if tokens == 2048 * world:
                assert ep_ops.engine_ep_census_state()["input_exchange_skips"] > before_skips
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = static(x, routing, w1, w2, weight_after_fc2=True)
            for expert in (0, 24, 8, -1):
                # Entire owners can become empty between replays.
                if expert < 0:
                    ids.copy_(torch.rand(tokens, 32, device="cuda").topk(top_k, dim=1).indices.int())
                else:
                    ids.copy_((torch.arange(top_k, device="cuda", dtype=torch.int32) + expert).expand(tokens, -1))
                probs.uniform_()
                graph.replay()
                expected = reference(x, routing, w1, w2, weight_after_fc2=True)
                assert torch.equal(got.rows.view(torch.uint8), expected.rows.view(torch.uint8))
            # Captured NCCL work retains the communicator until its graph is
            # released. Free it before destroying the process group.
            del graph, got, expected
            torch.cuda.synchronize()
    assert ep_ops.engine_ep_census_state()["input_exchange_skips"] > 0
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires two SM90 GPUs")
def test_nccl_engine_dispatch_matches_trainer_during_graph_replay():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    world = int(os.environ.get("ISOEXEC_TEST_EP_WORLD", "2"))
    mp.spawn(_worker, args=(world, port), nprocs=world, join=True)
