"""Compare the actual EP exchange paths with the same simple expert callback, excluding model GEMMs."""

import json
import os
import socket
import statistics

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from isoexec.ops.moe.tests.test_engine_ep_dispatch_gpu import _combine


def _inner(rows, routing, gate_up, down, **kw):
    from isoexec.ops.moe.carriers import ExpertOutputs

    value = rows.float() * routing.probs
    return ExpertOutputs(value, "permuted", routing, extra=torch.arange(rows.shape[0], device=rows.device))


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    from isoexec.ops.moe import expert_parallel as e
    from isoexec.ops.moe.carriers import RoutingResult
    from isoexec.schema import Axis, Placement

    group = dist.group.WORLD
    axis, one = Axis(world, rank, group), Axis(1, 0, None)
    placement = Placement(tp=axis, ep=axis, dp=one, pp=one, etp=one, cp=one, side="engine", leaves=8)
    torch.manual_seed(1189)
    x = torch.randn(400, 2048, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(400, 256, device="cuda").topk(8, dim=1).indices.int()
    probs = torch.rand(400, 8, device="cuda")
    route = RoutingResult(ids, probs, None)
    w1, w2 = x.new_empty(256 // world, 2, 2048), x.new_empty(256 // world, 2048, 1)
    results, expected = {}, None
    with torch.no_grad():
        for reuse in (False, True):
            fn = e.engine_expert_dispatch(_inner, ep=world, ep_rank=rank, ep_group=group, combine=_combine,
                                          placement=placement, reuse_tp_inputs=reuse)
            for _ in range(3):
                fn(x, route, w1, w2)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = fn(x, route, w1, w2)
            graph.replay()
            if expected is None:
                expected = output.rows.clone()
            else:
                assert torch.equal(output.rows.view(torch.uint8), expected.view(torch.uint8))
            samples = []
            for _ in range(10):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / 10)
            elapsed = torch.tensor(statistics.median(samples), device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            results["reuse_tp_inputs" if reuse else "before"] = elapsed.item()
            del graph, output
            torch.cuda.synchronize()
    if rank == 0:
        print(json.dumps({"case": "EP4 B400 K8 H2048, same simple expert callback", "median_us": results}), flush=True)
    dist.destroy_process_group()


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    world = int(os.environ.get("ISOEXEC_TEST_EP_WORLD", "4"))
    mp.spawn(_worker, args=(world, port), nprocs=world, join=True)


if __name__ == "__main__":
    main()
