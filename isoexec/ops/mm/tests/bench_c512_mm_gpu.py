"""Qualify unchanged GEMM K loops at the actual 27B C512 decode sizes.

This is an explicit local GPU command, never a job submission. It does not
install a tile or change a runtime default. Timings cover rotating weights in
one graph; they are component measurements, not a C512 throughput prediction.
"""

import argparse
import json
import statistics


# TP4 shapes in Qwen3.8-27B's captured model; row-parallel PIK GEMMs are separate.
SHAPES = (("gdn.in_proj", 5120, 4120), ("attn.qkv", 5120, 3584),
          ("mlp.gate/up", 5120, 4352), ("vocab", 5120, 62080))


def program_tiles(m, n, bm, bn, sms):
    """The vendored persistent loop's logical tile ownership, without CUDA."""
    if min(m, n, bm, bn, sms) <= 0:
        raise ValueError("positive dimensions and program count required")
    count = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    return [range(pid, count, sms) for pid in range(min(sms, count))]


def _config(tiles, m, k, n, dtype):
    key = (k, n, dtype)
    cfg = tiles._DECODE_TILE_TABLE.get(key, tiles._TILE_TABLE.get(key, tiles._STOCK_CFG[dtype]))
    small = tiles._DECODE_SMALL_M.get(key)
    if small and m <= small[0]:
        cfg = small[1]
    large = tiles._DECODE_LARGE_M.get(key)
    if large and m >= large[0]:
        cfg = large[1]
    return dict(cfg)


def _time(torch, fn):
    for _ in range(2):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(8):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000 / 8 / len(outputs))
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[216, 219])
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--site", choices=[s[0] for s in SHAPES], action="append")
    args = parser.parse_args()
    if any(m < 1 or m >= 1024 for m in args.rows):
        parser.error("rows must be in the existing decode bucket [1, 1023]")
    if any(mult not in (1, 2, 3, 4) for mult in args.multipliers):
        parser.error("multipliers must be 1, 2, 3 or 4")

    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("an SM90 CUDA GPU is required; a skip cannot pass")
    import triton
    from isoexec.ops.mm import mm_tiles as tiles
    from isoexec.ops.mm.tests.bench_decode_plans_gpu import run_programs
    torch.manual_seed(463846)
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "triton": triton.__version__, "cuda": torch.version.cuda,
              "runtime_defaults_changed": False, "full_C512_measured": False, "cases": []}
    with torch.no_grad():
        for site, k, n in SHAPES:
            if args.site and site not in args.site:
                continue
            # Even the narrowest pair is >80 MB, beyond H100/H200 L2. Both
            # weights execute in every replay, with no allocation in the graph.
            weights = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * .05 for _ in range(2)]
            for m in args.rows:
                inputs = [torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * .05 for _ in weights]
                timing_inputs = [x.clone() for x in inputs]
                cfg = _config(tiles, m, k, n, weights[0].dtype)
                configs = [cfg | {"NUM_SMS_MULTIPLIER": mult} for mult in args.multipliers]
                # Compare each candidate to the original vendored kernel, not
                # merely to the current output tile. Include subnormal inputs
                # and crossing the M=1024 trainer/decode boundary on same rows.
                for scale in (1.0, 2.0**-65):
                    x = torch.randn(1024, k, device="cuda", dtype=torch.bfloat16) * scale
                    probe_weight = weights[0] if scale == 1 else weights[0] * scale
                    expected = tiles._stock()(x, probe_weight.t())[:m].clone()
                    for candidate in configs:
                        actual = run_programs(x[:m], probe_weight.t(), candidate)
                        if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                            raise AssertionError((site, m, candidate, "cross-M raw bits differ"))
                    del actual, expected, x, probe_weight
                timings = []
                for candidate in configs:
                    def calls(candidate=candidate):
                        return [run_programs(x, w.t(), candidate) for x, w in zip(inputs, weights)]
                    # Mutating the graph's operands checks that replay is not
                    # accidentally measuring a result retained from capture.
                    graph = torch.cuda.CUDAGraph()
                    calls()
                    with torch.cuda.graph(graph):
                        outputs = calls()
                    for sign in (1, -1, 1):
                        for x in inputs:
                            x.fill_(sign * .0625)
                        graph.replay()
                        for actual, x, w in zip(outputs, inputs, weights):
                            expected = tiles._stock()(x, w.t())
                            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                                raise AssertionError((site, m, candidate, "mutable graph raw bits differ"))
                    del graph, outputs, actual, expected
                    # Use the original finite input population for timing.
                    for x, original in zip(inputs, timing_inputs):
                        x.copy_(original)
                    timings.append({"cfg": candidate, "us_per_GEMM": _time(torch, calls)})
                row = {"site": site, "M": m, "K": k, "N": n, "bitwise": "passed",
                       "weight_bytes_per_replay": sum(w.numel() * w.element_size() for w in weights),
                       "timings": timings}
                result["cases"].append(row)
                print(json.dumps(row), flush=True)
                del inputs, timing_inputs, calls
            del weights
    print("C512_MM=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
