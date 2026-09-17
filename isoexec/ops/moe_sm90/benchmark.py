"""H100 CUDA-graph benchmark; run as ``python -m isoexec.ops.moe_sm90.benchmark``.

cuBLAS bmm uses uniform expert populations and is a favorable native baseline.
Its full-K FC2 is a throughput reference, not the rounded-tree operation. The
separate cuBLAS tree baseline implements the leaf rounding/tree with HBM leaves.
The existing Triton kernels implement the fixed-order operation without HBM leaves.
"""

import argparse
import json
import statistics

import torch

from ._extension import extension
from .ops import fc1, fc1_glu, fc2, make_plan


def time_us(fn, repeat=20):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(10):
                fn()
    torch.cuda.current_stream().wait_stream(stream)
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (repeat * 10))
    return statistics.median(samples)


def case(e, m, h, inter, leaves, triton_baseline=True):
    x = torch.randn((e * m, h), device="cuda", dtype=torch.bfloat16)
    gu = torch.randn((e, inter * 2, h), device="cuda", dtype=x.dtype)
    down = torch.randn((e, h, inter), device="cuda", dtype=x.dtype)
    a2 = torch.randn((e * m, inter), device="cuda", dtype=x.dtype)
    p = torch.rand(e * m, device="cuda")
    plan = make_plan(torch.arange(e + 1, device="cuda", dtype=torch.int32) * m, e * m)
    out1 = torch.empty((e * m, inter * 2), device="cuda", dtype=x.dtype)
    outg = torch.empty((e * m, inter), device="cuda", dtype=x.dtype)
    out2 = torch.empty((e * m, h), device="cuda", dtype=torch.float32)
    native1 = torch.empty((e, m, inter * 2), device="cuda", dtype=x.dtype)
    native2 = torch.empty((e, m, h), device="cuda", dtype=x.dtype)

    def cublas_glu():
        torch.bmm(x.view(e, m, h), gu.transpose(1, 2), out=native1)
        extension().activation(native1.view(e * m, inter * 2), p, outg)

    def cublas_tree():
        width = inter // leaves
        parts = [
            torch.bmm(
                a2.view(e, m, inter)[:, :, i * width : (i + 1) * width],
                down[:, :, i * width : (i + 1) * width].transpose(1, 2),
            ).float()
            for i in range(leaves)
        ]
        while len(parts) > 1:
            parts = [parts[j] + parts[j + 1] for j in range(0, len(parts), 2)]
        return parts[0]

    fns = {
        "cuda_fc1": lambda: fc1(x, gu, plan, out=out1),
        "cuda_fc1_glu": lambda: fc1_glu(x, gu, plan, p, out=outg),
        "cuda_fc2_tree": lambda: fc2(a2, down, plan, leaves=leaves, out=out2),
        "cublas_fc1": lambda: torch.bmm(x.view(e, m, h), gu.transpose(1, 2), out=native1),
        "cublas_fc1_glu": cublas_glu,
        "cublas_fc2_full_k": lambda: torch.bmm(a2.view(e, m, inter), down.transpose(1, 2), out=native2),
        "cublas_fc2_fp32_full_k": lambda: extension().native_bmm(a2, down, out2),
        "cublas_fc2_tree": cublas_tree,
    }
    if triton_baseline:
        import triton.language as tl

        from ..moe.moe_epilogue_kernel import invoke_fused_moe_fc1_glu_kernel
        from ..moe.moe_fused_leaftree import invoke_fused_moe_leaftree_kernel

        padded_m = (m + 63) // 64 * 64
        token_ids = torch.full((e * padded_m,), e * m, device="cuda", dtype=torch.int32)
        for expert in range(e):
            token_ids[expert * padded_m : expert * padded_m + m] = torch.arange(
                expert * m, (expert + 1) * m, device="cuda", dtype=torch.int32
            )
        expert_ids = torch.arange(e, device="cuda", dtype=torch.int32).repeat_interleave(padded_m // 64)
        total = torch.tensor(e * padded_m, device="cuda", dtype=torch.int32)
        cfg = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
        fns["triton_fc1_glu"] = lambda: invoke_fused_moe_fc1_glu_kernel(
            x, gu, outg, p, token_ids, expert_ids, total, cfg, tl.bfloat16
        )
        fns["triton_fc2_tree"] = lambda: invoke_fused_moe_leaftree_kernel(
            a2, down, out2.view(e * m, 1, h), token_ids, expert_ids, total, leaves, cfg, tl.bfloat16
        )

    times = {name: round(time_us(fn), 3) for name, fn in fns.items()}
    return {
        "experts": e,
        "rows_per_expert": m,
        "hidden": h,
        "intermediate": inter,
        "leaves": leaves,
        "us": times,
        "fc1_tflops": round(4 * e * m * h * inter / times["cuda_fc1_glu"] / 1e6, 2),
        "fc2_tflops": round(2 * e * m * h * inter / times["cuda_fc2_tree"] / 1e6, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", help="E,M,H,I,L; can be repeated")
    parser.add_argument("--no-triton", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    shapes = args.shape or [
        "64,1,2048,768,8",
        "64,16,2048,768,8",
        "64,64,2048,768,8",
        "64,256,2048,768,8",
        "8,512,2048,1536,8",
    ]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "timing": "median of 5 CUDA-event samples; 20 replays of a 10-call CUDA graph; warm weights",
        "cases": [],
    }
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)
    with torch.no_grad():
        for spec in shapes:
            result = case(*map(int, spec.split(",")), triton_baseline=not args.no_triton)
            print(json.dumps(result), flush=True)
            report["cases"].append(result)
    if args.output:
        from pathlib import Path

        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
