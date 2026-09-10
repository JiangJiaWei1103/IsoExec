"""The throughput check that pays for the vendoring freeze. §4's one invisible cost, made visible.

kernel-ownership.md §4: *"Vendoring freezes performance, and no gate will tell you. `mm` runs on
every step of every host and upstream keeps tuning it; our copy will not track those improvements,
and a bitwise gate stays green while throughput quietly decays. Either pair each vendored kernel
with a throughput regression check, or accept the freeze knowingly and record that acceptance."*

We build the check. It is an A/B **in one process against the installed upstream**, on the same real
per-rank shapes `mm_vendor_biteq_gpu.py` gates, which is exactly the comparison that goes red when
upstream retunes and we do not:

  * TODAY it reads 1.00x, because the copy is byte-identical and compiles to the same PTX. A number
    materially away from 1.00x today would mean the copy is not what it claims to be.
  * AFTER A WHEEL BUMP where upstream retunes `matmul_persistent`, this is the thing that says so in
    milliseconds rather than in a quarterly throughput review. `test_mm_vendor_provenance_cpu.py`
    tells you the source moved; this tells you whether it moved in a direction that costs us.

Together those two are the whole maintenance contract for the copy: *what changed* and *what it is
worth*. Neither alone is sufficient -- a source change that does not help is fine to ignore, and a
performance change with no source change is a triton/toolchain event, not an upstream one.

METHOD. CUDA events, 20 warmup + 50 timed iterations per arm per round, in two alternating A/B
rounds so a clock or power excursion during the measurement hits both arms, and the MINIMUM over
all 100 iterations as each arm's estimate. Minimum, not mean or median: every source of
error in a GPU kernel timing is additive -- launch queueing, a neighbouring process, a clock step --
so the smallest observation is the least contaminated estimate of the kernel's actual cost, and the
mean of a heavy right tail is a measure of the machine, not of the kernel.

THRESHOLD, and the noise floor that goes with it. 1.05 (5%), which is well inside the 2.6-4x
differences that matter for this kernel and outside the residual spread of the min statistic.
Paired with a 5 us ABSOLUTE floor, because half these shapes are launch-bound: `(64,2048)` at M=512
is 79 us of mostly launch overhead, where a 4 us jitter reads as 5% and means nothing about
throughput. A ratio is only a regression when it is BOTH above the ratio threshold and above the
absolute floor -- otherwise the check cries wolf, and a check that cries wolf gets muted, which is
the "scheduled means never" failure all over again. The floor is small next to the 3.4x regression
this project spent a day discovering by measurement, so nothing that matters hides under it.

Run: one GPU, as a file.
    python -m isoexec.ops.mm.tests.mm_vendor_throughput_gpu
"""

from __future__ import annotations

import argparse
import statistics
import sys

import torch

from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm.tests.mm_vendor_biteq_gpu import (
    SHAPES_9B,
    SHAPES_35B,
    _upstream,
)

#: One decode-shaped M and one prefill-shaped M per shape. The freeze costs on both sides of the
#: bucket boundary and for different reasons -- decode is launch/occupancy bound, prefill is
#: tile-efficiency bound -- so a single M would miss half of what upstream tunes.
MS = (512, 4096)

WARMUP = 20
ITERS = 50
ROUNDS = 2  # A/B pairs; each arm therefore gets ROUNDS * ITERS samples
DEFAULT_TOL = 1.05
#: Below this absolute delta a ratio is launch-overhead jitter, not a throughput decay. See METHOD.
NOISE_FLOOR_MS = 0.005

#: Same allocation cap as the bitwise gate, so the two run on the same shape set.
_MAX_OUT_ELEMS = 1 << 27


def _time(fn, a, b) -> list:
    """Per-iteration milliseconds for one round. The caller reduces; see METHOD on why by min."""
    for _ in range(WARMUP):
        fn(a, b, bias=None)
    torch.cuda.synchronize()
    times = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(a, b, bias=None)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return times


def run(tol: float = DEFAULT_TOL, models=("35B", "9B")) -> bool:
    up_matmul, _bi = _upstream()
    V.configure_fp16_block_size_n(torch.cuda.current_device())

    shapes = (SHAPES_35B if "35B" in models else []) + (SHAPES_9B if "9B" in models else [])
    prov = V.provenance()
    print(
        f"[MM-VENDOR-PERF] vendored {prov['project']} {prov['commit']} vs installed "
        f"{__import__('vllm').__version__} on {torch.cuda.get_device_name(0)}; "
        f"min of {ROUNDS * ITERS} iters after {WARMUP} warmup, {ROUNDS} alternating A/B rounds. "
        f"ratio = ours/upstream, fail above {tol:.2f}x AND above {NOISE_FLOOR_MS * 1000:.0f} us.",
        flush=True,
    )
    print(f"{'shape':>18}  {'M':>6}  {'upstream ms':>12}  {'ours ms':>10}  {'ratio':>7}  {'TFLOP/s':>8}  label")

    torch.manual_seed(0)
    regressions = []
    ratios = []
    for K, N, dtype, label in shapes:
        for M in MS:
            if M * N > _MAX_OUT_ELEMS:
                continue
            a = torch.randn(M, K, device="cuda", dtype=dtype) * 0.05
            b = (torch.randn(N, K, device="cuda", dtype=dtype) * 0.05).t()
            # A/B/A/B: any drift in clocks or power state during the measurement hits both arms.
            up_s, ours_s = [], []
            for _ in range(ROUNDS):
                up_s += _time(up_matmul, a, b)
                ours_s += _time(V.matmul_persistent, a, b)
            up, ours = min(up_s), min(ours_s)
            ratio = ours / up if up > 0 else float("inf")
            ratios.append(ratio)
            tflops = (2.0 * M * N * K) / (ours * 1e-3) / 1e12
            regressed = ratio > tol and (ours - up) > NOISE_FLOOR_MS
            flag = "  <-- REGRESSION" if regressed else ("  (under the noise floor)" if ratio > tol else "")
            print(
                f"{f'({K},{N})':>18}  {M:>6}  {up:>12.4f}  {ours:>10.4f}  {ratio:>6.3f}x  "
                f"{tflops:>8.1f}  {label}{flag}",
                flush=True,
            )
            if regressed:
                regressions.append(f"({K},{N},{dtype}) {label} M={M}: {ratio:.3f}x ({up:.4f} -> {ours:.4f} ms)")
            del a, b
        torch.cuda.empty_cache()

    ok = not regressions
    if ratios:
        print(
            f"\n[MM-VENDOR-PERF] {len(ratios)} measurements; ratio median {statistics.median(ratios):.3f}x "
            f"min {min(ratios):.3f}x max {max(ratios):.3f}x  "
            f"(fail = above {tol:.2f}x AND above the {NOISE_FLOOR_MS * 1000:.0f} us floor).",
            flush=True,
        )
    for r in regressions:
        print(f"[MM-VENDOR-PERF]   REGRESSION {r}", flush=True)
    if not ok:
        print(
            "[MM-VENDOR-PERF] The vendored copy is now materially slower than the installed "
            "upstream. This is §4's freeze cost arriving: upstream retuned `mm` and our copy did "
            "not. Re-extract from the new wheel (which re-runs the bitwise gate as its evidence), "
            "or record in kernel-ownership.md what we are choosing to pay and why.",
            flush=True,
        )
    print(f"RESULT: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--models", default="35B,9B")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("RESULT: SKIP (no CUDA)")
        return 0
    return 0 if run(args.tol, tuple(m.strip() for m in args.models.split(","))) else 1


if __name__ == "__main__":
    sys.exit(main())
