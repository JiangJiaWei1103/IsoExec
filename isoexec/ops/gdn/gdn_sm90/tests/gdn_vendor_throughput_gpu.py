"""The throughput check that pairs the vendored GDN kernels, per kernel-ownership.md 4.

    *"Vendoring freezes performance, and no gate will tell you. [...] our copy will not track those
    improvements, and a bitwise gate stays green while throughput quietly decays. Either pair each
    vendored kernel with a throughput regression check, or accept the freeze knowingly."*

This is that check, and it answers two different questions with the same measurements.

1. **DID VENDORING COST ANYTHING TODAY?** `vendored / upstream` on identical inputs. The two are
   the same source under the same Triton, so the honest expectation is 1.00 and anything outside a
   few percent means the copy is not what we think it is (a different config pinned, a different
   compilation, an accidental `.contiguous()`). This ratio is the regression gate: it fails the run.

2. **WHAT IS THE FREEZE WORTH WATCHING?** `pinned / autotuned` on upstream's own tree. Our nine
   autotune configs are pinned at index 0 for determinism, which is a numerics decision, not a
   tuning one -- index 0 is simply the first config the kernel declares. This ratio is the price
   the contract already pays, measured rather than assumed, and it is the number that tells a
   future reader whether re-vendoring at a newer upstream is worth a gate re-run. It is REPORTED,
   never failed on: a slow-but-deterministic kernel is the deal we signed.

   The measurement order matters and is not negotiable: autotuned must be timed BEFORE anything
   pins, because `pin_fla_autotune_configs` is idempotent and process-global. The original config
   lists are snapshotted and restored anyway, so this file can be imported after a pin.

Run: one GPU, as a file.
    python -m isoexec.ops.gdn.gdn_sm90.tests.gdn_vendor_throughput_gpu
"""

from __future__ import annotations

import argparse
import statistics

import torch

from isoexec.ops.conv.conv_sm90.vendored import causal_conv1d as V_CONV
from isoexec.ops.gdn.gdn_sm90.tests.gdn_vendor_biteq_gpu import (
    GEOMETRIES,
    _cu,
    _expand,
    _inputs,
    _state_pool,
    _upstream,
)
from isoexec.ops.gdn.gdn_sm90.vendored_fla import chunk as V_chunk
from isoexec.ops.gdn.gdn_sm90.vendored_fla import fused_recurrent as V_rec
from isoexec.ops.gdn.gdn_sm90.vendored_fla import fused_sigmoid_gating as V_gate
from isoexec.ops.gdn.gdn_sm90.vendored_fla import index as V_index
from isoexec.ops.gdn.gdn_sm90.vendored_fla import l2norm as V_l2

DEV = "cuda"
C = 64

#: The two workloads a GDN layer actually runs: a prefill-sized packed batch and a decode step.
#: Not the bit-gate's full pack list -- a timing harness wants few, representative, long-running
#: shapes, and a 4-token pack measures launch overhead rather than the kernel.
WORKLOADS = [
    ("prefill pack 4x1024", [1024, 1024, 1024, 1024]),
    ("prefill pack ragged", [150, 37, 64, 201, 1024]),
    ("decode 64 seqs", [1] * 64),
]

#: Fail the run if the vendored copy is more than this much slower than upstream's. Same source,
#: same Triton: the gap should be noise. Wide enough that a shared GPU does not cause false alarms,
#: narrow enough to catch a different pinned config or an extra copy.
REGRESSION_TOLERANCE = 1.15


def _burst(fn, iters: int) -> float:
    """Milliseconds per call over one uninterrupted burst."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _calibrate(fn, target_ms: float = 25.0) -> int:
    """Calls per burst so one burst takes ~`target_ms`. A 4us kernel and a 5ms kernel then get
    comparable statistics for comparable wall-clock cost."""
    fn()
    torch.cuda.synchronize()
    per_call = _burst(fn, 3)
    return max(3, min(200, int(target_ms / max(per_call, 1e-4))))


def _time_ab(fa, fb, *, warmup: int = 10, rounds: int = 25, target_ms: float = 25.0):
    """Paired A/B timing. Returns (min A, min B, MEDIAN OF PER-ROUND RATIOS).

    Every choice here is forced by what the first version of this file measured -- 3.8us for
    `l2norm_fwd` in one phase and 43us for the same work in another, and a chunked forward whose
    vendored/upstream ratio wandered between 0.72 and 1.33 across consecutive measurements:

    * ALTERNATE within a round. These kernels allocate their output on every call, so a burst
      measures the caching allocator as much as the kernel, and the allocator's state depends on
      everything timed before it. Timing A and B in separate phases compares two allocator states.
    * The RATIO is a MEDIAN OF PAIRED RATIOS, not a ratio of aggregates. Contamination on this box
      is common-mode and arrives in phases -- another process, an allocator fallback to
      `cudaMalloc`, a clock excursion -- and pairing inside the round is what cancels it. A ratio of
      two minima taken from different phases does not cancel anything, which is exactly how a
      1.465x "regression" appeared for two copies of one kernel.
    * The absolute times shown are MINIMA, because the contaminant is one-sided: the fastest burst
      is the best estimate of the kernel, while an average reports how busy the box was.
    * The burst length is CALIBRATED per kernel, so a 4us kernel is not measured three calls at a
      time and a 5ms kernel does not cost a minute a row.
    """
    for _ in range(warmup):
        fa()
        fb()
    torch.cuda.synchronize()
    iters = max(_calibrate(fa, target_ms), _calibrate(fb, target_ms))
    a, b, ratios = [], [], []
    for _ in range(rounds):
        ta, tb = _burst(fa, iters), _burst(fb, iters)
        a.append(ta)
        b.append(tb)
        ratios.append(ta / tb if tb else float("nan"))
    return min(a), min(b), statistics.median(ratios)


def _time(fn, *, warmup: int = 10, rounds: int = 9) -> float:
    """Unpaired form, for a measurement with nothing to pair against."""
    return _time_ab(fn, fn, warmup=warmup, rounds=rounds)[0]


def _snapshot_configs(U):
    """Every upstream autotuner's declared config list, so the pin can be undone for a measurement."""
    from isoexec.ops.gdn.gdn_sm90.gdn_batch_invariant import (
        _FLA_KERNELS,
        _autotuner,
        _import_upstream,
    )

    saved = []
    for module_name, kernel_name in _FLA_KERNELS:
        at = _autotuner(_import_upstream, module_name, kernel_name)
        if at is not None:
            saved.append((at, list(at.configs)))
    return saved


def _restore(saved):
    """Give upstream its full config list back, so the next measurement is genuinely autotuned."""
    for at, configs in saved:
        at.configs = list(configs)
        at.cache.clear()


def _pin_upstream():
    """Re-pin vLLM's tree after `_restore`, bypassing the process-global idempotence guard.

    `pin_fla_autotune_configs()` is idempotent by design -- it must be, because half a dozen call
    sites invoke it before their first launch. That makes it the wrong tool here: this file
    deliberately UNPINS upstream to measure the autotuned baseline, and a second call to the public
    function is a no-op, so every geometry after the first would have compared a pinned vendored
    tree against an UNPINNED upstream one. That is not a vendoring regression, it is an autotuner
    dispatch overhead, and it showed up as a fictitious 12% win for the vendored copy in the first
    full sweep. Pin the tree directly instead.
    """
    from isoexec.ops.gdn.gdn_sm90.gdn_batch_invariant import (
        _import_upstream,
        _pin_tree,
    )

    return _pin_tree(_import_upstream, 0)


def _cases(U, H, HV, K, V, lens, seed):
    """(name, vendored_call, upstream_call) for every vendored kernel on this geometry/workload."""
    cu = _cu(lens)
    t = _inputs(lens, H, HV, K, V, seed)
    q_raw, k_raw = _expand(t["q_raw"], H, HV), _expand(t["k_raw"], H, HV)
    q, k = V_l2.l2norm_fwd(q_raw), V_l2.l2norm_fwd(k_raw)
    ci_v = V_index.prepare_chunk_indices(cu.clone(), C)
    co_v = V_index.prepare_chunk_offsets(cu.clone(), C)
    ci_u = U["index"].prepare_chunk_indices(cu.clone(), C)
    co_u = U["index"].prepare_chunk_offsets(cu.clone(), C)
    pool_v, sidx = _state_pool(lens, HV, V, K)
    pool_u = pool_v.clone()

    def chunk(mod, ci, co):
        return lambda: mod.chunk_gated_delta_rule(
            q=q,
            k=k,
            v=t["v"],
            g=t["gl"],
            beta=t["beta"],
            cu_seqlens=cu,
            chunk_indices=ci,
            chunk_offsets=co,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )

    def recurrent(mod, pool):
        return lambda: mod.fused_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=t["v"],
            g=t["gl"],
            beta=t["beta"],
            scale=None,
            initial_state=pool,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=sidx,
            use_qk_l2norm_in_kernel=False,
        )

    def gating(mod, pool):
        return lambda: mod.fused_sigmoid_gating_delta_rule_update(
            A_log=t["A_log"],
            a=t["a"],
            b=t["b"],
            dt_bias=t["dt_bias"],
            q=q_raw,
            k=k_raw,
            v=t["v"],
            initial_state=pool,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=sidx,
            use_qk_l2norm_in_kernel=True,
        )

    D, N, T = 2 * H * K + HV * V, len(lens), sum(lens)
    g = torch.Generator(device=DEV).manual_seed(seed)
    xc = torch.randn(T, D, generator=g, device=DEV, dtype=torch.bfloat16).transpose(0, 1)
    w = torch.randn(D, 4, generator=g, device=DEV, dtype=torch.bfloat16)
    bi = torch.randn(D, generator=g, device=DEV, dtype=torch.bfloat16)
    states = torch.zeros(N + 1, D, 3, dtype=torch.bfloat16, device=DEV)
    cidx = torch.arange(1, N + 1, dtype=torch.int32, device=DEV)
    has0 = torch.zeros(N, dtype=torch.bool, device=DEV)
    xd = torch.randn(N, D, generator=g, device=DEV, dtype=torch.bfloat16)
    dstate = torch.randn(N + 1, D, 3, generator=g, device=DEV, dtype=torch.bfloat16)

    def conv_fn(mod):
        return lambda: mod.causal_conv1d_fn(
            xc,
            w,
            bi,
            conv_states=states,
            query_start_loc=cu,
            cache_indices=cidx,
            has_initial_state=has0,
            activation="silu",
        )

    def conv_update(mod):
        return lambda: mod.causal_conv1d_update(
            xd, dstate, w, bi, activation="silu", conv_state_indices=cidx
        )

    # The third field says whether this kernel is REACHED BY THE PIN. Only the chunked forward is:
    # it launches all nine autotuned kernels (cumsum, kkt, solve_tril, wy_fast, delta_h, chunk_o).
    # `l2norm_fwd` declares autotuners but its default path (`USE_DEFAULT_FLA_NORM=0`) runs the
    # fixed-MBLOCK `l2norm_fwd_kernel2`, and the recurrent, gating and conv kernels declare none at
    # all -- so for those, pinned and autotuned are the same code and the ratio would be pure noise.
    return [
        ("l2norm_fwd", lambda: V_l2.l2norm_fwd(q_raw), lambda: U["l2"].l2norm_fwd(q_raw), False),
        ("chunk_gated_delta_rule", chunk(V_chunk, ci_v, co_v), chunk(U["chunk"], ci_u, co_u), True),
        ("fused_recurrent_gdr", recurrent(V_rec, pool_v), recurrent(U["rec"], pool_u), False),
        ("fused_sigmoid_gating_update", gating(V_gate, pool_v), gating(U["gate"], pool_u), False),
        ("causal_conv1d_fn", conv_fn(V_CONV), conv_fn(U["conv"]), False),
        ("causal_conv1d_update", conv_update(V_CONV), conv_update(U["conv"]), False),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="one geometry, one workload")
    ap.add_argument("--rounds", type=int, default=25, help="paired A/B rounds per kernel")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("SKIP: no CUDA device")
        return 0
    try:
        U = _upstream()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: vLLM not importable, nothing to compare against ({e})")
        return 0

    print(f"[gdn-vendor-throughput] {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    geometries = GEOMETRIES[:1] if args.quick else GEOMETRIES
    workloads = WORKLOADS[:1] if args.quick else WORKLOADS

    saved = _snapshot_configs(U)  # BEFORE any pin: these are the autotuner's real config lists
    from isoexec.ops.gdn.gdn_sm90.gdn_batch_invariant import pin_fla_autotune_configs

    rows = []
    for gi, (glabel, H, HV, K, V, _W) in enumerate(geometries):
        for wi, (wlabel, lens) in enumerate(workloads):
            seed = 1000 * gi + wi
            # (2) autotuned upstream, first, while nothing is pinned. Only for the kernels the pin
            # actually reaches; for the others "autotuned" and "pinned" are the same instructions.
            _restore(saved)
            auto = {
                name: _time(up)
                for name, _ours, up, pinned in _cases(U, H, HV, K, V, lens, seed)
                if pinned
            }
            # (1) both trees pinned, which is what production runs. Paired, so the vendored/upstream
            # ratio is not a comparison of two allocator states.
            pin_fla_autotune_configs()  # vendored tree (idempotent; a no-op after the first pass)
            _pin_upstream()  # NOT idempotent-guarded: `_restore` above just undid this
            for name, ours, up, pinned in _cases(U, H, HV, K, V, lens, seed):
                t_v, t_u, ratio = _time_ab(ours, up, rounds=args.rounds)
                rows.append((f"{glabel} / {wlabel}", name, t_v, t_u, auto.get(name), ratio))

    print(
        f"\n{'geometry / workload':<46}{'kernel':<30}"
        f"{'vendored':>10}{'upstream':>10}{'v/u':>8}{'autotuned':>11}{'pin/auto':>10}"
    )
    worst = 0.0
    for case, name, t_v, t_u, t_a, vu in rows:
        worst = max(worst, vu)
        flag = "  <== REGRESSION" if vu > REGRESSION_TOLERANCE else ""
        auto_cols = f"{t_a:>10.4f}m{t_u / t_a:>10.3f}" if t_a else f"{'n/a':>11}{'n/a':>10}"
        print(f"{case:<46}{name:<30}{t_v:>9.4f}m{t_u:>9.4f}m{vu:>8.3f}{auto_cols}{flag}")

    pins = [t_u / t_a for _, _, _, t_u, t_a, _ in rows if t_a]
    print(
        f"\n[gdn-vendor-throughput] vendored/upstream worst {worst:.3f} (tolerance {REGRESSION_TOLERANCE});"
        f" pinned/autotuned over the {len(pins)} pin-reached row(s):"
        f" median {statistics.median(pins):.3f}, max {max(pins):.3f}"
    )
    print(
        "  v/u is the regression gate: same source, so ~1.00 is the only honest answer.\n"
        "  pin/auto is the standing price of determinism, reported and NOT failed on. >1 would mean\n"
        "  the pinned config is slower than what the autotuner would have picked here. It measures\n"
        "  TWO things at once and both belong in the number: the quality of config index 0, and the\n"
        "  per-launch dispatch the autotuner charges for choosing at all -- Triton short-circuits\n"
        "  that when a kernel has exactly one config, which is what pinning leaves it with."
    )
    ok = worst <= REGRESSION_TOLERANCE
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
