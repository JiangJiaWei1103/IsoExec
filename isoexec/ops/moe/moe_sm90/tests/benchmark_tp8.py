"""Eight-rank CUDA-graph MoE benchmark using the production owner combine.

Launch with torchrun --nproc_per_node=8. The workload needs no checkpoint.
It includes stable routing, both expert GEMMs, the rank tree and expert combine;
router projection/top-k selection and shared experts are outside the timed region.
Use --save-reference then --reference for byte comparisons between revisions.
An optional --baseline-so directory selects a pre-tuning extension with the old
materialized prologue, while leaving the owner communication code identical.
"""

import argparse
import json
import os
import statistics
import sys
from contextlib import nullcontext

import torch
import torch.distributed as dist

from isoexec.tests.incumbent.bindings import OpBinding
from isoexec.ops.moe.carriers import RoutingResult
from isoexec.ops.moe.moe_sm90 import ops
from isoexec.ops.moe.moe_sm90.integration import expert_mlp
from isoexec.ops.moe.moe_sm90.moe_combine_backward import fused_combine
from isoexec.ops.moe.moe_sm90.moe_pik_combine_owner import _engine_owner_dispatch, engine_owner_counts
from isoexec.runtimes.parallel import ExpertParallel
from isoexec.tests.incumbent.table import make_expert_reduce
p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--baseline-so")
p.add_argument("--reference")
p.add_argument("--save-reference")
p.add_argument("--tokens", default="1,8,32,128,512,2048")
a = p.parse_args()
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
torch.set_num_threads(1)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
if a.baseline_so:
    sys.path.insert(0, a.baseline_so)
    import isoexec_moe_sm90_cuda as ext

    ops.extension = lambda: ext
    ops._can_gather_fc1 = lambda *args: False
    ops.make_plan_from_counts = lambda counts, rows: ops.make_plan(
        torch.cat((counts.new_zeros(1), counts.cumsum(0))).int(), rows
    )
    expert_mlp.supports_compact_root = False
xp = ExpertParallel(ep=1, ep_rank=0, etp=8, etp_rank=rank, group=dist.group.WORLD)
binding = make_expert_reduce(OpBinding(expert_mlp, "cuda_wgmma_v1"), xp, 8, deferred=True)
torch.manual_seed(177 + rank)
E, H, I = 256, 2048, 64
w1 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) * 0.02
w2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) * 0.02
saved = {}
ref = torch.load(a.reference, weights_only=True) if a.reference else None
with open(a.output, "w") if rank == 0 else nullcontext() as f, torch.no_grad():
    for T in map(int, a.tokens.split(",")):
        torch.manual_seed(177 + T)
        x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.5
        vals, ids = torch.randn(T, E, device="cuda").topk(8, dim=-1)
        routing = RoutingResult(ids.int().contiguous(), vals.softmax(-1).contiguous(), None)

        def eager(routed, shared, tokens=T):
            assert shared is None
            return fused_combine(routed.rows, routed.extra, tokens, rows=routed.combine_rows)

        def fn(x=x, routing=routing, eager=eager):
            routed = binding.fn(x, routing, w1, w2)
            return _engine_owner_dispatch(routed, None, dist.group.WORLD, eager)

        y = fn()
        assert torch.isfinite(y).all(), (rank, T, "nonfinite")
        for _ in range(3):
            y = fn()
        if ref is not None:
            assert torch.equal(y.cpu().view(torch.uint8), ref[str(T)].view(torch.uint8)), (rank, T)
        if rank == 0 and a.save_reference:
            saved[str(T)] = y.cpu()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        for _ in range(5):
            graph.replay()
        dist.barrier()
        torch.cuda.synchronize()
        samples = []
        for _ in range(10):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 100)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(y.view(torch.uint8), out.view(torch.uint8)), (rank, T, "graph")
        times = [None] * 8
        dist.all_gather_object(times, statistics.median(samples))
        if rank == 0:
            row = {
                "tokens": T,
                "rank_median_us": times,
                "max_rank_median_us": max(times),
                "owner": engine_owner_counts(),
                "exact_reference": ref is not None,
            }
            print(json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")
            f.flush()
        dist.barrier()
if rank == 0 and a.save_reference:
    torch.save(saved, a.save_reference)
dist.destroy_process_group()
