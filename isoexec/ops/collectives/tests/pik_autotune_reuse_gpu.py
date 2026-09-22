"""GPU evidence for shared PIK tuning-key reuse; no runtime flags or kernels are replaced.

Run on one explicitly assigned GPU with private PIK/TRITON caches and --out outside
the source workspace. The real fused-tree autotuner and its full current config
space are exercised. Compilation is primed before paired timing, so reported
first-use timings isolate tuning-cache misses rather than compilation order.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from isoexec.ops.collectives.pik_bootstrap import ensure_pik


def check_warm_graph(pg, ac):
    """Compare representative seeded configs under graphs, without Python gaps."""
    from pik.codegen import fused_tree_kernel

    rows = []
    cases = (
        ("tiny_narrow", 17, 17, 16, 8, 256, torch.bfloat16),
        ("qwen9b_dense_tp4", 224, 129, 1536, 2, 4096, torch.bfloat16),
        ("qwen35_shared_tp1", 255, 129, 64, 8, 2048, torch.bfloat16),
        ("glm_expert_tp2", 320, 257, 192, 4, 2048, torch.float32),
    )
    for name, m, seed_m, leaf, leaves, n, dtype in cases:
        torch.manual_seed(441)
        x = torch.randn(m, leaf * leaves, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, leaf * leaves, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(m, n, device="cuda", dtype=torch.float32)
        seed_out = torch.empty(seed_m, n, device="cuda", dtype=torch.float32)
        tuner = fused_tree_kernel(leaves, dtype == torch.bfloat16)
        reference = None
        for floor in (384, 1, 384, 1):
            ac._BUCKET_FLOOR = floor
            tuner.cache.clear()
            if floor == 1:
                pg._dispatch(x[:seed_m], w, seed_out, leaf, leaves, "fused", dtype)
            pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
            if reference is None:
                reference = out.clone()
            assert torch.equal(out.view(torch.int32), reference.view(torch.int32))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(100):
                    pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
            times = []
            for _ in range(5):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(30):
                    graph.replay()
                end.record()
                end.synchronize()
                times.append(begin.elapsed_time(end) / 3000)
            assert torch.equal(out.view(torch.int32), reference.view(torch.int32))
            cfg = tuner.best_config
            row = {
                "case": name,
                "M": m,
                "seed_M": seed_m if floor == 1 else m,
                "floor": floor,
                "graph_kernel_ms": statistics.median(times),
                "config": {"kwargs": cfg.kwargs, "warps": cfg.num_warps, "stages": cfg.num_stages},
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def check_schedule_precision(pg):
    """Exercise the real picker, admission, benchmark and leaf-plan cache isolation."""
    from pik.plan import ReductionPlan

    torch.manual_seed(909)
    x = torch.randn(160, 1024, device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16) * 0.1
    dispatch_original, bench_original = pg._dispatch, pg._bench_schedules
    benchmarking = [False]
    calls = []

    def dispatch(*a, **kw):
        if benchmarking[0]:
            calls.append(kw.get("leaf_dtype", a[6] if len(a) > 6 else torch.float32))
        return dispatch_original(*a, **kw)

    def bench(*a, **kw):
        benchmarking[0] = True
        try:
            return bench_original(*a, **kw)
        finally:
            benchmarking[0] = False

    pg._dispatch, pg._bench_schedules = dispatch, bench
    pg._SCHED_CACHE.clear()
    rows = []
    try:
        for dtype in (torch.bfloat16, torch.float32):
            calls.clear()
            plan = ReductionPlan(num_leaves=8, leaf_dtype=dtype)
            got = pg.ti_gemm(x, w, plan=plan)
            expected = pg.ti_gemm(x, w, plan=plan, schedule="cublas")
            torch.cuda.synchronize()
            assert calls and all(d == dtype for d in calls), (dtype, calls)
            assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
            rows.append(
                {
                    "leaf_dtype": str(dtype),
                    "bench_dispatches": len(calls),
                    "all_bench_dispatches_use_plan_dtype": True,
                    "bit_mismatches": 0,
                    "schedule_cache_entries": len(pg._SCHED_CACHE),
                }
            )
        assert len(pg._SCHED_CACHE) == 2, "Precision plans must not share a schedule cache key"
        # m=1 deliberately selects cuBLAS. A forced fused schedule can fail
        # cross-provider equality at an exotic stride/N; never count that
        # forced path as a production-admitted implementation.
        for m in (1, 160, 513):
            xx = torch.randn(m, 1392, device="cuda", dtype=torch.bfloat16)[:, :1376]
            ww = torch.randn(257, 1392, device="cuda", dtype=torch.bfloat16)[:, :1376]
            old_keys = set(pg._SCHED_CACHE)
            plan = ReductionPlan(num_leaves=1, leaf_dtype=torch.float32)
            got = pg.ti_gemm(xx, ww, plan=plan)
            expected = pg.ti_gemm(xx, ww, plan=plan, schedule="cublas")
            assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
            new_keys = set(pg._SCHED_CACHE) - old_keys
            assert new_keys and all(pg._SCHED_CACHE[k] == "cublas" for k in new_keys)
            rows.append(
                {"geometry": "mimo_unseen_output", "M": m, "actual_schedule": "cublas", "production_bit_mismatches": 0}
            )
        return rows
    finally:
        pg._dispatch, pg._bench_schedules = dispatch_original, bench_original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schedule-only", action="store_true")
    parser.add_argument("--warm-graph-only", action="store_true")
    parser.add_argument("--cases", help="Comma-separated geometry names; default all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.device_count() == 1, "Expose exactly the assigned GPU"
    ensure_pik()
    from pik import autotune_cache as ac
    from pik import gemm as pg
    from pik.codegen import fused_tree_kernel

    expected = Path(__file__).resolve().parents[1] / "pik"
    assert Path(pg.__file__).resolve().parent == expected
    assert Path(ac.__file__).resolve().parent == expected
    if args.warm_graph_only:
        rows = check_warm_graph(pg, ac)
        (args.out / "warm-graph.json").write_text(json.dumps({"passed": True, "rows": rows}, indent=2) + "\n")
        print(json.dumps(rows), flush=True)
        return
    if args.schedule_only:
        rows = check_schedule_precision(pg)
        (args.out / "schedule-precision.json").write_text(json.dumps({"passed": True, "rows": rows}, indent=2) + "\n")
        print(json.dumps(rows), flush=True)
        return
    # Covers small decode, the formerly exact interval, and both bucket boundaries.
    ms = (1, 17, 64, 129, 160, 192, 224, 255, 256, 257, 320, 384, 385, 511, 512, 513)
    # name, leaf width, local leaves, output width, leaf dtype, padded input stride
    cases = (
        ("qwen9b_dense_tp4", 1536, 2, 4096, torch.bfloat16, False),
        ("qwen35_shared_tp1", 64, 8, 2048, torch.bfloat16, False),
        ("glm_expert_tp2", 192, 4, 2048, torch.float32, False),
        ("mimo_unseen_output", 1376, 1, 257, torch.float32, True),
        ("tiny_narrow", 16, 8, 256, torch.bfloat16, False),
    )
    receipt = {
        "provider": str(pg.__file__),
        "cache_provider": str(ac.__file__),
        "device": torch.cuda.get_device_name(),
        "cases": [],
        "scope": "Real fused schedule; cache-miss timing after compilation priming, not end-to-end training",
    }
    for index, (name, leaf, leaves, width, dtype, padded) in enumerate(cases):
        if args.cases and name not in args.cases.split(","):
            continue
        torch.manual_seed(1234 + index)
        k = leaf * leaves
        stride = k + (16 if padded else 0)
        xall = (torch.randn(max(ms), stride, device="cuda") * 0.25).bfloat16()
        wall = (torch.randn(width, stride, device="cuda") * 0.1).bfloat16()
        w = wall[:, :k]
        tuner = fused_tree_kernel(leaves, dtype == torch.bfloat16)
        assert isinstance(tuner.cache, ac._BucketedCache)
        bench_original = tuner._bench
        benches = [0]

        def count_bench(*a, _benches=benches, _original=bench_original, **kw):
            _benches[0] += 1
            return _original(*a, **kw)

        tuner._bench = count_bench
        tensors = {}
        references = {}
        for m in ms:
            x = xall[:m, :k]
            out = torch.empty((m, width), device="cuda", dtype=torch.float32)
            tensors[m] = (x, out)
            pg._dispatch(x, w, out, leaf, leaves, "cublas", dtype)
            references[m] = out.clone()

        # Exact-M priming also establishes an independent bitwise oracle and
        # compiles every shape specialization before either measured arm.
        ac._BUCKET_FLOOR = 0
        tuner.cache.clear()
        reference_mismatches = {}
        for m, (x, out) in tensors.items():
            pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
            mismatch = int((out.view(torch.int32) != references[m].view(torch.int32)).sum().item())
            reference_mismatches[m] = mismatch
            if not padded:
                assert mismatch == 0, (name, m, "exact-vs-cublas")
            # The deliberately exotic layout may be refused by production's
            # cross-provider admission. It still tests tiling reuse against
            # exact-M tuning of the same schedule, without claiming admission.
            references[m] = out.clone()
        torch.cuda.synchronize()
        case = {
            "name": name,
            "leaf_k": leaf,
            "local_leaves": leaves,
            "N": width,
            "leaf_dtype": str(dtype),
            "input_stride": stride,
            "configured_candidates": len(tuner.configs),
            "oracle": "exact-M fused; independently checked against cuBLAS",
            "exact_M_vs_cublas_bit_mismatches": reference_mismatches,
            "arms": [],
        }
        for floor in (384, 1):
            ac._BUCKET_FLOOR = floor
            tuner.cache.clear()
            rows = []
            for m, (x, out) in tensors.items():
                # Capture actual arguments entering the underlying JIT, not
                # merely the cache key; bucketing must never pad model inputs.
                observed = []

                def observe(*a, _observed=observed, **kw):
                    _observed.append((a[3], a[6], a[7], a[8], a[9]))

                tuner.fn.add_pre_run_hook(observe)
                before = benches[0]
                start = time.perf_counter()
                pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                tuner.fn.pre_run_hooks.remove(observe)
                assert observed and all(v == (m, x.stride(0), x.stride(1), w.stride(0), w.stride(1)) for v in observed)
                mismatch = int((out.view(torch.int32) != references[m].view(torch.int32)).sum().item())
                assert mismatch == 0, (name, floor, m, mismatch)
                # Median of three event-timed batches; no tuning or hooks here.
                times = []
                for _ in range(3):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(30):
                        pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
                    end.record()
                    end.synchronize()
                    times.append(begin.elapsed_time(end) / 30)
                rows.append(
                    {
                        "M": m,
                        "benchmark_calls": benches[0] - before,
                        "first_use_seconds": elapsed,
                        "warm_ms": statistics.median(times),
                        "bit_mismatches": mismatch,
                        "actual_arguments_verified": True,
                    }
                )
            # Warmed graph capture and repeated replay at an irregular M.
            x, out = tensors[160]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                pg._dispatch(x, w, out, leaf, leaves, "fused", dtype)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out.view(torch.int32), references[160].view(torch.int32))
            case["arms"].append(
                {
                    "floor": floor,
                    "rows": rows,
                    "graph_bitwise": True,
                    "cache_entries": len(tuner.cache),
                    "benchmark_calls": sum(r["benchmark_calls"] for r in rows),
                    "first_use_seconds": sum(r["first_use_seconds"] for r in rows),
                }
            )
            print(json.dumps({"case": name, **{k: v for k, v in case["arms"][-1].items() if k != "rows"}}), flush=True)
        tuner._bench = bench_original
        receipt["cases"].append(case)
        (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    receipt["passed"] = True
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        "PASS: autotuner reuse, exact runtime arguments, exact-M bits and warm graphs; cuBLAS differences recorded",
        flush=True,
    )


if __name__ == "__main__":
    main()
