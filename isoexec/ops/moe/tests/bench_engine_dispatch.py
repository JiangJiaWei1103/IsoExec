"""Captured EP4 packing and returned-term timings for B400, top-k 8, hidden 2048.

Run: python -m isoexec.ops.moe.tests.bench_engine_dispatch
Compares word-preserving operations with the existing torch reference; no model throughput claim.
"""

import json
import statistics

import torch

from isoexec.ops.moe.engine_dispatch import pack_routes, restore_terms
from isoexec.ops.moe.tests.test_engine_dispatch_gpu import check, reference


def main():
    torch.set_grad_enabled(False)
    torch.manual_seed(843)
    x = torch.randn(100, 2048, device="cuda", dtype=torch.bfloat16)
    idx = torch.rand(100, 256, device="cuda").topk(8, dim=1).indices.int()
    probs = torch.rand(100, 8, device="cuda")
    cases = {
        "before": lambda: reference(x, idx, probs, 4, 64, 800, -1),
        "fused": lambda: pack_routes(x, idx, probs, ep=4, local_experts=64, capacity=800, padding_expert=-1),
    }
    check(cases["fused"](), cases["before"]())
    result = {}
    for name, fn in cases.items():
        for _ in range(4):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _out = fn()
        for _ in range(5):
            graph.replay()
        samples = []
        for _ in range(20):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 30)
        result[name] = statistics.median(samples)
    print(
        json.dumps(
            {
                "case": "EP4 packing B400 K8 H2048",
                "gpu": torch.cuda.get_device_name(),
                "median_us": result,
                "speedup": result["before"] / result["fused"],
            }
        ),
        flush=True,
    )
    slots, tokens, ascending = cases["fused"]()[:3]
    back = torch.randn(3200, 2048, device="cuda")

    def old_restore():
        mine = back.index_select(0, slots)
        return mine.new_empty(800, 2048).index_copy_(0, tokens * 8 + ascending, mine)

    def new_restore():
        return restore_terms(back, slots, ascending, 8)

    assert torch.equal(old_restore().view(torch.uint8), new_restore().view(torch.uint8))
    result = {}
    for name, fn in {"before": old_restore, "fused": new_restore}.items():
        for _ in range(4):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _out = fn()
        for _ in range(5):
            graph.replay()
        samples = []
        for _ in range(20):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 30)
        result[name] = statistics.median(samples)
    print(
        json.dumps(
            {
                "case": "EP4 returned terms B400 K8 H2048",
                "median_us": result,
                "speedup": result["before"] / result["fused"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
