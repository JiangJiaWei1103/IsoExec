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
    for tokens in (1, 7, 405):
        torch.manual_seed(882)
        x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16) * 0.1
        ids = torch.empty(tokens, 2, device="cuda", dtype=torch.int32)
        probs = torch.empty(tokens, 2, device="cuda")
        routing = RoutingResult(ids, probs, None)
        w1 = torch.randn(8, 256, 128, device="cuda", dtype=x.dtype) * 0.02
        w2 = torch.randn(8, 128, 128, device="cuda", dtype=x.dtype) * 0.02
        w1, w2 = w1.chunk(world)[rank].contiguous(), w2.chunk(world)[rank].contiguous()
        static = ep_ops.engine_expert_dispatch(expert_mlp, ep=world, ep_rank=rank, ep_group=group,
                                               combine=_combine, placement=placement)
        reference = ep_ops.expert_dispatch(expert_mlp, ep=world, ep_rank=rank, ep_group=group,
                                            combine=_combine, placement=placement)
        with torch.no_grad():
            ids[:, 0] = 0
            ids[:, 1] = 1
            probs.fill_(0.5)
            for _ in range(3):
                static(x, routing, w1, w2, weight_after_fc2=True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = static(x, routing, w1, w2, weight_after_fc2=True)
            for expert in (0, 6, 2):
                # Entire owners can become empty between replays.
                ids[:, 0] = expert
                ids[:, 1] = expert + 1
                probs.uniform_()
                graph.replay()
                expected = reference(x, routing, w1, w2, weight_after_fc2=True)
                assert torch.equal(got.rows.view(torch.uint8), expected.rows.view(torch.uint8))
            # Captured NCCL work retains the communicator until its graph is
            # released. Free it before destroying the process group.
            del graph, got, expected
            torch.cuda.synchronize()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires two SM90 GPUs")
def test_nccl_engine_dispatch_matches_trainer_during_graph_replay():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(2, port), nprocs=2, join=True)
