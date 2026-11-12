"""Measure the 27B/35B TP4 decode projections after their bitwise gates pass."""

import json
import statistics

import torch

from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm import mm_tiles as T


def timing(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    samples = []
    for _ in range(15):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 20)
    del output, graph
    return statistics.median(samples)


@torch.no_grad()
def main():
    torch.manual_seed(913)
    results = []
    for k, n in ((5120, 4120), (5120, 3584), (5120, 8704), (2048, 3088), (2048, 2304), (2048, 256)):
        key = (k, n, torch.bfloat16)
        cfg = T._DECODE_TILE_TABLE[key]
        weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
        for m in (176, 400):
            x = torch.randn(m, k, device="cuda", dtype=weight.dtype) * 0.05
            stock = lambda x=x, weight=weight: V.matmul_persistent(x, weight.t())
            tiled = lambda x=x, weight=weight, cfg=cfg: T._run_tiled(x, weight.t(), cfg)
            assert torch.equal(stock().view(torch.int16), tiled().view(torch.int16)), (m, key)
            before, after = timing(stock), timing(tiled)
            results.append({"M": m, "K": k, "N": n, "stock_us": before, "tiled_us": after,
                            "speedup": before / after})
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "projections": results}), flush=True)


if __name__ == "__main__":
    main()
