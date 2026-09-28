"""Benchmark: gdn_cpr_sm90 against gdn_sm90, native vLLM / FlashInfer, upstream FLA and the retired Triton CPR chain.

Production shapes (Qwen3.5-35B-A3B / 9B: Hk16 Hv32; Qwen3.6-27B: Hk16 Hv48; K = V = 128):
  engine TP8   decode N in {1,8,32,64,128,256,512}; prefill T = 2048 (1x2048), 4096 (2x2048), 10240 (5x2048)
  trainer TP4  T = 2048 [2048], 8192 [3100,1900,2600,592], 20480 [10240,5900,3100,1240]; fwd and fwd+bwd
  many         engine TP8 and trainer TP4 T = 8192 and 20480 with N = 16..512 equal sequences

Arms (identical inputs; q/k/v are views of one post-conv mixed_qkv row, as the engine hands them over):
  cpr     this family: prefill/decode with its state pool (engine), stateless prefill (trainer fwd),
          integration.gdn_cpr_sm90_core (trainer fwd+bwd); prefills pass the host copy of cu_seqlens, as the
          engine (query_start_loc_cpu) and the trainer have it
  cpr_train / cpr_train_fused   actual trainer_forward including all backward saves, at trainer shapes;
          cpr / cpr_fused at those shapes remain stateless prefill, so their costs are separately visible
  cpr_prepared / cpr_train_prepared   parallel WY preparation followed by fused state/output per sequence;
          this third mode writes WY operands to a workspace and is distinct from the fully fused mode
  sm90    gdn_sm90 (strict token recurrence), same state handling
  native  vLLM on SM90: fused_post_conv_prep + FlashInfer chunk_gated_delta_rule (prefill, trainer fwd),
          fused_recurrent_gated_delta_rule_packed_decode (decode)
  fla     upstream FLA chunk_gated_delta_rule, in-kernel l2norm/gating (trainer fwd, fwd+bwd; prefill)
  oldcpr  the retired Triton CPR forward gdn_sm90/gdn_cpr.gdn_native_cpr_fwd (host-synchronising: eager only)

Timing: CUDA events, 5 warmup + 20 timed calls, mean; eager and CUDA graph (graph replays hold `reps` calls).
Decode is timed with 16-step graphs for every arm. cpr is reported per chunk quarter: `rows0-15` ... `rows48-63`
(16 consecutive steps from row 0/16/32/48; the last quarter contains the boundary step, the in-kernel resync);
`amortized` = the mean of the four = the cost per token over a chunk; `boundary_extra` = a single-step graph at
row 63 minus one at row 56. `coldL2` rows evict L2 before every step (a model's other layers do; the flush's own
time is subtracted). Nothing is host-driven.

Needs vLLM (native arms) and an FLA checkout (ISOEXEC_FLA_SOURCE, as for the trainer backward):

  python -m isoexec.ops.gdn.gdn_cpr_sm90.bench --model qwen3_5_35b_a3b --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")
import torch

FLA_ROOT = os.environ.get("ISOEXEC_FLA_SOURCE", "")
BF16, FP32 = torch.bfloat16, torch.float32
MODELS = {"qwen3_5_35b_a3b": (16, 32), "qwen3_5_9b": (16, 32), "qwen3_6_27b": (16, 48)}
DECODE_N = [1, 8, 32, 64, 128, 256, 512]
PREFILL = [(2048, [2048]), (4096, [2048, 2048]), (10240, [2048] * 5)]
TRAIN = [(2048, [2048]), (8192, [3100, 1900, 2600, 592]), (20480, [10240, 5900, 3100, 1240])]
MANY_N = (16, 32, 64, 128, 256, 512)
MANY_TRAIN = [(T, [T // n] * n) for T in (8192, 20480) for n in MANY_N]
MANY_PREFILL = [(T, [T // n] * n) for T in (8192, 20480) for n in MANY_N]


# ------------------------------------------------------------------------------------------------ timing
def time_eager(fn, warmup=5, runs=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(runs)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return statistics.fmean(s.elapsed_time(e) for s, e in ev)


_FLUSH = None


def time_graph(fn, reset=None, warmup=5, runs=20, reps=1, cold=False):
    """Capture `reps` calls; time replays (reset, if given, runs between replays, untimed). `cold`: every call
    is preceded by a 96 MB write that evicts L2 (as the other layers of a model do between two calls of one
    layer); the flush's own time, measured the same way, is subtracted."""
    global _FLUSH
    if cold:
        if _FLUSH is None:
            _FLUSH = torch.empty(96 * 2**20 // 4, device="cuda", dtype=torch.float32)
        inner, flush = fn, _FLUSH

        def fn():
            flush.fill_(1.0)
            return inner()

        return time_graph(fn, reset, warmup, runs, reps) - time_graph(lambda: flush.fill_(1.0), None, warmup, runs, reps)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())   # inputs were made on the current stream
    with torch.cuda.stream(side):
        for _ in range(3):
            if reset:
                reset()
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    if reset:
        reset()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    times = []
    for i in range(warmup + runs):
        if reset:
            reset()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        if i >= warmup:
            times.append(s.elapsed_time(e) / reps)
    del g
    return statistics.fmean(times)


def close(a, b, rtol=2e-2, atol=2e-3):
    a, b = a.float(), b.float()
    return bool(torch.isfinite(a).all()) and (a - b).abs().max().item() <= atol + rtol * b.abs().max().item()


# ------------------------------------------------------------------------------------------------ kernels
class Arms:
    def __init__(self):
        from isoexec.ops.gdn.gdn_cpr_sm90 import ops as cpr
        from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_cpr_sm90_core
        from isoexec.ops.gdn.gdn_sm90 import ops as sm90
        from isoexec.ops.gdn.gdn_sm90.integration import gdn_sm90_core

        self.cpr, self.cpr_core, self.sm90, self.sm90_core = cpr, gdn_cpr_sm90_core, sm90, gdn_sm90_core
        from vllm.model_executor.layers.fla.ops import fused_gdn_prefill_post_conv as v_prep
        from vllm.model_executor.layers.fla.ops import fused_recurrent as v_rec
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as Q

        self.v_prep, self.v_rec, self.Q = v_prep, v_rec, Q
        if FLA_ROOT and FLA_ROOT not in sys.path:
            sys.path.insert(0, FLA_ROOT)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        self.fla = chunk_gated_delta_rule
        try:
            from isoexec.ops.gdn.gdn_sm90 import gdn_cpr

            self.oldcpr = gdn_cpr.gdn_native_cpr_fwd
        except Exception:  # noqa: BLE001
            self.oldcpr = None


def rnd(shape, seed, scale=1.0, dtype=BF16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)


def params(hv, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    A_log = torch.log(torch.empty(hv, device="cuda", dtype=torch.float32).uniform_(1, 16, generator=g)).to(BF16)
    dt_bias = (torch.randn(hv, device="cuda", generator=g) * 0.5).to(BF16)
    return A_log, dt_bias


def split(y, hk, hv):
    q = y[:, : hk * 128].unflatten(1, (hk, 128))
    k = y[:, hk * 128: 2 * hk * 128].unflatten(1, (hk, 128))
    v = y[:, 2 * hk * 128:].unflatten(1, (hv, 128))
    return q, k, v


# ------------------------------------------------------------------------------------------------ cases
def prefill_case(A: Arms, hk, hv, T, lanes, engine: bool):
    """Engine prefill (fresh prompts, states written) or trainer forward (no state)."""
    N = len(lanes)
    y = rnd((T, 2 * hk * 128 + hv * 128), 31, 0.5)
    a, b = rnd((T, hv), 32), rnd((T, hv), 33)
    A_log, dt_bias = params(hv, 34)
    cu = torch.tensor([0] + [sum(lanes[: i + 1]) for i in range(N)], device="cuda", dtype=torch.int32)
    q, k, v = split(y, hk, hv)
    rows = torch.arange(1, N + 1, device="cuda", dtype=torch.int32)
    null = torch.full((N,), -1, device="cuda", dtype=torch.int32)
    cpr_pool = A.cpr.CprState.allocate(N + 1, hv, "cuda") if engine else None
    sm90_pool = torch.zeros(N + 1, hv, 128, 128, device="cuda", dtype=FP32) if engine else None
    ssm_n = torch.zeros(N + 1, hv, 128, 128, device="cuda", dtype=FP32)
    # Fresh prompts on every replay, matching CPR's NULL input slots. Do not feed a previous replay's
    # final state into the next one, or time allocating/zeroing a different initial state for each arm.
    initial = torch.zeros(N, hv, 128, 128, device="cuda", dtype=FP32)
    rows_long = rows.long()
    arms = {}

    cu_host = cu.cpu()

    def cpr():
        if engine:
            return A.cpr.prefill(q, k, v, a, b, A_log, dt_bias, cu, state=cpr_pool, slot_in=null, slot_out=rows,
                                 cu_seqlens_cpu=cu_host)
        return A.cpr.prefill(q, k, v, a, b, A_log, dt_bias, cu, cu_seqlens_cpu=cu_host)

    def sm90():
        if engine:
            return A.sm90.prefill(q, k, v, a, b, A_log, dt_bias, cu, state=sm90_pool, slot_in=null, slot_out=rows,
                                  max_seqlen=max(lanes))
        return A.sm90.prefill(q, k, v, a, b, A_log, dt_bias, cu, max_seqlen=max(lanes))

    def native():
        qn, kn, vn, g, beta = A.v_prep.fused_post_conv_prep(conv_output=y, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                                                           num_k_heads=hk, head_k_dim=128, head_v_dim=128,
                                                           apply_l2norm=True, output_g_exp=False)
        o, fin = A.Q.fi_chunk_gated_delta_rule(qn.unsqueeze(0), kn.unsqueeze(0), vn.unsqueeze(0), g.unsqueeze(0),
                                               beta.unsqueeze(0), initial, engine, cu, use_qk_l2norm_in_kernel=False)
        if engine:
            ssm_n[rows_long] = fin.to(FP32)
        return o[0]

    cu_cpu = cu.cpu().long().pin_memory()   # pinned: FLA's host-side chunk index copy is graph-capturable
    cu_long, A_f, dt_f = cu.long(), A_log.float(), dt_bias.float()   # persistent: FLA caches chunk indices per tensor

    def fla():
        with torch.no_grad():
            o, fin = A.fla(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), a.unsqueeze(0), b.unsqueeze(0),
                         use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_gate_in_kernel=True,
                         A_log=A_f, dt_bias=dt_f, cu_seqlens=cu_long, cu_seqlens_cpu=cu_cpu,
                         output_final_state=engine)
            if engine:
                ssm_n[rows_long] = fin.to(FP32)
        return o[0]

    def cpr_fused():   # the fused prefill mode, forced (ops.choose_prefill_mode picks per pack)
        with A.cpr._prefill_mode("fused"):
            return cpr()

    def cpr_two_pass():
        with A.cpr._prefill_mode("two_pass"):
            return cpr()

    def cpr_prepared():
        with A.cpr._prefill_mode("prepared"):
            return cpr()

    arms = {"cpr": (cpr, True), "cpr_two_pass": (cpr_two_pass, True), "cpr_fused": (cpr_fused, True),
            "cpr_prepared": (cpr_prepared, True),
            "sm90": (sm90, True), "native": (native, True),
            "fla": (fla, True)}
    if not engine:
        def cpr_train():
            return A.cpr.trainer_forward(q, k, v, a, b, A_log, dt_bias, cu, cu_seqlens_cpu=cu_host)[0]

        def cpr_train_fused():
            with A.cpr._prefill_mode("fused"):
                return cpr_train()

        def cpr_train_two_pass():
            with A.cpr._prefill_mode("two_pass"):
                return cpr_train()

        def cpr_train_prepared():
            with A.cpr._prefill_mode("prepared"):
                return cpr_train()

        train_inputs = [x.detach().requires_grad_(True) for x in (q, k, v, a, b, A_f, dt_f)]

        def fla_train():
            with torch.enable_grad():
                tq, tk, tv, ta, tb, tA, tdt = train_inputs
                o, _ = A.fla(tq.unsqueeze(0), tk.unsqueeze(0), tv.unsqueeze(0), ta.unsqueeze(0), tb.unsqueeze(0),
                             use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_gate_in_kernel=True,
                             A_log=tA, dt_bias=tdt, cu_seqlens=cu_long, cu_seqlens_cpu=cu_cpu)
            return o[0]

        arms.update(cpr_train=(cpr_train, True), cpr_train_fused=(cpr_train_fused, True),
                    cpr_train_two_pass=(cpr_train_two_pass, True),
                    cpr_train_prepared=(cpr_train_prepared, True),
                    fla_train=(fla_train, True))
    if A.oldcpr is not None:
        def oldcpr():
            with torch.no_grad():
                return A.oldcpr(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), a, b, A_log, dt_bias,
                                cu_seqlens=cu, chunk_size=64)[0]
        arms["oldcpr"] = (oldcpr, False)
    return arms


def train_fb_case(A: Arms, hk, hv, T, lanes):
    N = len(lanes)
    y = rnd((T, 2 * hk * 128 + hv * 128), 42, 0.5)
    a, b = rnd((T, hv), 43), rnd((T, hv), 44)
    A_log, dt_bias = params(hv, 45)
    do = rnd((T, hv, 128), 46, 0.01)
    cu = torch.tensor([0] + [sum(lanes[: i + 1]) for i in range(N)], device="cuda", dtype=torch.int32)
    cu_cpu = cu.cpu().long()
    q, k, v = split(y, hk, hv)
    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a, b, A_log, dt_bias)]

    def run(core):
        def f():
            with torch.enable_grad():
                o = core(*leaves, cu, max_seqlen=max(lanes))
                grads = torch.autograd.grad(o, leaves, do)
            return (o.detach(), *grads)
        return f

    def fla():
        with torch.enable_grad():
            ql, kl, vl, al, bl, Al, dl = leaves
            o, _ = A.fla(ql.unsqueeze(0), kl.unsqueeze(0), vl.unsqueeze(0), al.unsqueeze(0), bl.unsqueeze(0),
                         use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_gate_in_kernel=True,
                         A_log=Al.float(), dt_bias=dl.float(), cu_seqlens=cu.long(), cu_seqlens_cpu=cu_cpu)
            grads = torch.autograd.grad(o, leaves, do.unsqueeze(0))
        return (o.detach()[0], *grads)

    return {"cpr": (run(A.cpr_core), False), "sm90": (run(A.sm90_core), False), "fla": (fla, False)}


def decode_case(A: Arms, hk, hv, N):
    y = rnd((N, 2 * hk * 128 + hv * 128), 14, 0.5)
    a, b = rnd((N, hv), 12), rnd((N, hv), 13)
    A_log, dt_bias = params(hv, 15)
    S0 = rnd((N, hv, 128, 128), 16, 0.05, dtype=FP32)
    q, k, v = split(y, hk, hv)
    idx = torch.arange(1, N + 1, device="cuda", dtype=torch.int32)
    cpr_pool = A.cpr.CprState.allocate(N + 1, hv, "cuda")
    cpr_pool.load_initial(idx, S0)
    # a realistic open chunk: run 5 tokens through decode so rows 0..4 exist, then snapshot the record
    for _ in range(5):
        A.cpr.decode(q, k, v, a, b, A_log, dt_bias, cpr_pool, idx)
    snap = cpr_pool.data.clone()
    sm90_pool = torch.zeros(N + 1, hv, 128, 128, device="cuda", dtype=FP32)
    sm90_pool[1:] = S0
    ssm_n = sm90_pool.clone()
    out_c = torch.empty(N, hv, 128, device="cuda", dtype=BF16)
    out_n = torch.empty(N, 1, hv, 128, device="cuda", dtype=BF16)

    def cpr():
        return A.cpr.decode(q, k, v, a, b, A_log, dt_bias, cpr_pool, idx, out=out_c)

    def at_row(j):
        def reset():   # only the position: rewriting the ~180 KB/head records would leave L2 full of dirty lines
            cpr_pool.pos[1:] = j   # rows before j hold earlier steps' values; rows past j are never read
        return reset

    def sm90():
        return A.sm90.decode(q, k, v, a, b, A_log, dt_bias, sm90_pool, idx)

    def native():
        A.v_rec.fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=y, a=a, b=b, A_log=A_log, dt_bias=dt_bias, scale=128 ** -0.5, initial_state=ssm_n, out=out_n,
            ssm_state_indices=idx, use_qk_l2norm_in_kernel=True)
        return out_n[:, 0]

    return cpr, at_row, sm90, native, snap, cpr_pool


# ------------------------------------------------------------------------------------------------ driver
def fmt(x):
    return "-" if x is None else f"{x * 1000:.1f}"


def parse_sections(value):
    sections = value.split(",")
    allowed = {"decode", "prefill", "train_fwd", "many", "many_prefill", "many_train_fwd", "train_fwd_bwd"}
    if any(section not in allowed for section in sections):
        raise argparse.ArgumentTypeError(f"sections must be comma-separated members of {sorted(allowed)}")
    return sections


def vendor_parity(row):
    """Record exact graph-time ratios; saved trainer forward must meet the same vendor floor.

    FlashInfer has no backward-save mode. Its output-only time is nevertheless included in the
    requested strict acceptance target; ``cpr_train_over_fla_train`` exposes the training comparison.
    """
    missing = [name for name in ("native", "fla") if row.get(f"{name}_graph") is None]
    if missing:
        return f"missing vendor graph timing: {', '.join(missing)}"
    if any(not math.isfinite(row[f"{name}_graph"]) or row[f"{name}_graph"] <= 0 for name in ("native", "fla")):
        return "invalid vendor graph timing"
    best = min(row["native_graph"], row["fla_graph"])
    row["vendor_best_graph"] = best
    for name in ("cpr", "cpr_two_pass", "cpr_fused", "cpr_prepared", "cpr_train", "cpr_train_two_pass",
                 "cpr_train_fused", "cpr_train_prepared"):
        value = row.get(f"{name}_graph")
        if value is not None:
            row[f"{name}_over_vendor"] = value / best
            row[f"{name}_over_fla"] = value / row["fla_graph"]
            if row.get("fla_train_graph") is not None:
                row[f"{name}_over_fla_train"] = value / row["fla_train_graph"]
    target = "cpr_train" if "train_fwd" in row["site"] else "cpr"
    row["parity_target"] = target
    if row.get(f"{target}_graph") is None:
        return f"missing {target} graph timing"
    if not math.isfinite(row[f"{target}_graph"]) or row[f"{target}_graph"] <= 0:
        return f"invalid {target} graph timing"
    if not row.get(f"{target}_close", False):
        return f"{target} output comparison failed"
    if any(value is False for key, value in row.items() if key.endswith("_biteq_cpr")):
        return "CPR modes or trainer saves changed output bits"
    if row[f"{target}_graph"] > best:
        return f"{target} slower than faster vendor ({row[f'{target}_over_vendor']:.6f}x)"
    return None


def benchmark_metadata():
    import importlib.metadata

    source = Path(__file__).parent / "csrc"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.iterdir()) if p.is_file()}
    versions = {}
    for package in ("torch", "triton", "vllm", "flashinfer-python", "flash-linear-attention"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,clocks.sm,clocks.mem,power.limit,utilization.gpu",
                          "--format=csv"], capture_output=True, text=True, check=False)
    host_hashes = {name: hashlib.sha256((source.parent / name).read_bytes()).hexdigest()
                   for name in ("ops.py", "bench.py", "spec.py")}
    return dict(versions=versions, cuda=torch.version.cuda, gpu=gpu.stdout, source_sha256=hashes,
                host_source_sha256=host_hashes, timestamp_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), fla_source=FLA_ROOT,
                timing=dict(warmup=5, runs=20, graph_reps=1),
                semantics=dict(cpr="dispatched prefill output only (plus engine state when applicable)",
                               cpr_two_pass="forced two-pass prefill", cpr_fused="forced fused prefill",
                               cpr_prepared="parallel WY preparation then fused state/output; uses a WY workspace",
                               cpr_train="trainer_forward with all backward saves",
                               cpr_train_prepared="prepared mode with all backward saves",
                               native="FlashInfer output only (plus engine state when applicable)",
                               fla="FLA under no_grad (plus engine state when applicable)",
                               fla_train="FLA autograd forward with backward saves"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_5_35b_a3b", choices=list(MODELS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sections", type=parse_sections, default="decode,prefill,train_fwd,many,train_fwd_bwd")
    ap.add_argument("--require-vendor-parity", action="store_true",
                    help="Fail if a prefill/trainer-forward row is missing a vendor, incorrect, or slower than the faster vendor")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.model}.metadata.json").write_text(json.dumps(benchmark_metadata(), indent=2))
    Hk, Hv = MODELS[args.model]
    A = Arms()
    rows = []
    sections = args.sections

    if "decode" in sections:
        hk, hv = Hk // 8, Hv // 8
        for N in DECODE_N:
            cpr, at_row, sm90, native, snap, pool = decode_case(A, hk, hv, N)
            r = dict(site="decode", shape=f"N={N} hk={hk} hv={hv}")
            try:
                quarters = {j: time_graph(cpr, at_row(j), reps=16) for j in (0, 16, 32, 48)}
                cold = {j: time_graph(cpr, at_row(j), reps=16, cold=True) for j in (0, 16, 32, 48)}
                r["cpr_amortized_coldL2_graph"] = statistics.fmean(cold.values())
                for j, t in quarters.items():
                    r[f"cpr_rows{j}-{j + 15}_graph"] = t
                r["cpr_amortized_graph"] = statistics.fmean(quarters.values())
                r["cpr_boundary_extra_graph"] = time_graph(cpr, at_row(63), reps=1) - time_graph(cpr, at_row(56), reps=1)
                at_row(5)()
                r["cpr_eager"] = time_eager(cpr)   # consecutive steps from row 5
                r["sm90_graph"] = time_graph(sm90, reps=16)
                r["sm90_coldL2_graph"] = time_graph(sm90, reps=16, cold=True)
                r["sm90_eager"] = time_eager(sm90)
                r["native_graph"] = time_graph(native, reps=16)
                r["native_coldL2_graph"] = time_graph(native, reps=16, cold=True)
                r["native_eager"] = time_eager(native)
            except Exception as exc:  # noqa: BLE001
                r["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            rows.append(r)
            print(json.dumps(r), flush=True)

    for site, cases, engine in (("prefill", PREFILL, True), ("train_fwd", TRAIN, False),
                                ("many_prefill", MANY_PREFILL, True), ("many_train_fwd", MANY_TRAIN, False)):
        if site not in sections and not (site.startswith("many") and "many" in sections):
            continue
        tp = 8 if engine else 4
        hk, hv = Hk // tp, Hv // tp
        for T, lanes in cases:
            arms = prefill_case(A, hk, hv, T, lanes, engine)
            r = dict(site=site, shape=f"T={T} {lanes if len(lanes) < 5 else f'{len(lanes)}x{lanes[0]}'} hk={hk} hv={hv}")
            lengths_cpu = torch.tensor([0] + [sum(lanes[:i + 1]) for i in range(len(lanes))], dtype=torch.int32)
            r["selected_mode_id"] = A.cpr.choose_prefill_mode(len(lanes), T, hv, lengths_cpu)
            r["selected_mode"] = ("two_pass", "fused", "prepared")[r["selected_mode_id"]]
            if site.startswith("many"):   # the slow reference arms add nothing here
                arms = {k_: v_ for k_, v_ in arms.items()
                        if k_ in ("cpr", "cpr_two_pass", "cpr_fused", "cpr_prepared", "cpr_train",
                                  "cpr_train_two_pass", "cpr_train_fused", "cpr_train_prepared", "native",
                                  "fla", "fla_train")}
            ref = None
            for name, (fn, graphable) in arms.items():
                try:
                    out = fn()
                    if name == "native":
                        ref = out
                    r[f"{name}_eager"] = time_eager(fn)
                    r[f"{name}_graph"] = time_graph(fn) if graphable else None
                    r[f"{name}_out"] = out
                except Exception as exc:  # noqa: BLE001
                    r[f"{name}_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            cpr_reference = r.get("cpr_out")
            for name in arms:
                o = r.pop(f"{name}_out", None)
                if o is not None and ref is not None:
                    r[f"{name}_close"] = close(o, ref)
                if name.startswith("cpr") and o is not None and cpr_reference is not None:
                    r[f"{name}_biteq_cpr"] = torch.equal(o, cpr_reference)
            parity_error = vendor_parity(r)
            r["vendor_parity_pass"] = parity_error is None
            if parity_error is not None:
                r["vendor_parity_error"] = parity_error
            rows.append(r)
            print(json.dumps(r), flush=True)

    if "train_fwd_bwd" in sections:
        hk, hv = Hk // 4, Hv // 4
        for T, lanes in TRAIN:
            arms = train_fb_case(A, hk, hv, T, lanes)
            r = dict(site="train_fwd_bwd", shape=f"T={T} {lanes} hk={hk} hv={hv}")
            for name, (fn, _) in arms.items():
                try:
                    fn()
                    r[f"{name}_eager"] = time_eager(fn)
                except Exception as exc:  # noqa: BLE001
                    r[f"{name}_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rows.append(r)
            print(json.dumps(r), flush=True)

    (args.out / f"{args.model}.json").write_text(json.dumps(rows, indent=1))
    lines = [f"# {args.model} (us; graph = CUDA-graph replay, eager = per call incl. host)", ""]
    for r in rows:
        keys = [k for k in r if k.endswith(("_graph", "_eager"))]
        lines.append(f"- {r['site']} {r['shape']}: " + ", ".join(f"{k}={fmt(r[k])}" for k in keys)
                     + "".join(f", {k}={r[k]}" for k in r if k.endswith(("_close", "_error", "error"))))
    (args.out / f"{args.model}.md").write_text("\n".join(lines) + "\n")
    if args.require_vendor_parity:
        if not any("vendor_parity_pass" in r for r in rows):
            raise SystemExit("No prefill/trainer-forward rows were measured for vendor parity")
        failures = [r for r in rows if r.get("vendor_parity_pass") is False]
        if failures:
            raise SystemExit(f"Vendor parity failed for {len(failures)} rows; see {args.out / (args.model + '.json')}")


if __name__ == "__main__":
    main()
