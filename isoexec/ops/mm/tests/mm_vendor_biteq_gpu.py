"""The bitwise gate that licenses the vendored ``mm``: our copy == vLLM's, on the REAL shapes.

kernel-ownership.md §5.3: *"Vendor `mm` into `ops/mm/` with provenance, then gate bitwise against
the upstream function on the model's real GEMM shapes."* This is that gate, and it is what makes
the swap boring: while it is green, replacing vLLM's kernel object with ours cannot move a single
bit of any recorded evidence.

WHY REAL SHAPES AND NOT A SWEEP. The IsoExec copy comes from vLLM 0.22, while this test compares it
with the installed vLLM 0.30 implementation whose source has changed. Equality is therefore a
measured property of the listed cases, not a consequence of identical source and not a claim about
unlisted shapes. The shapes that matter here are the ones the two models actually run per rank.
They come from the model's GEMM census (`isoexec.nn.gemm_census`), plus the row-parallel widths the census
deliberately omits (pik calls cuBLASLt for those, but `mm_cublaslt`'s legacy table still names them
and they reach the Triton fallthrough whenever pik is off).

WHAT IS COMPARED. For every (shape x M x input population):

  * `torch.equal(ours, upstream)` -- what the acceptance asks for; and
  * a raw BIT-PATTERN comparison, which is strictly stronger: `torch.equal` treats -0.0 == +0.0 and
    would be blind to a sign-of-zero divergence, which is precisely the class a re-derived kernel
    would produce first. Zero differing elements is the pass condition, not "close".

INPUT POPULATIONS. Three, because a GEMM that agrees on well-scaled normals can still disagree in
the subnormal region: `randn*0.05` (production-like), `randn*2**-9` (drives products into the
subnormal/zero region), and a signed-zero population with exact zeros and sign-mixed rows.

M COVERAGE. Decode (M in 1..512) and prefill (M >= 1024) on both sides of `mm_cublaslt`'s bucket
boundary, since the engine decodes below it and the trainer scores above it.

Run: one GPU, as a file.
    python -m isoexec.ops.mm.tests.mm_vendor_biteq_gpu
"""

from __future__ import annotations

import argparse
import sys

import torch

from isoexec.ops.mm import mm_batch_invariant as V

# ------------------------------------------------------------------------------------------------
# The real per-rank shapes. (K, N, dtype, label). Derived, not invented -- see `_census_shapes`
# below, which re-derives them from the model folder when a checkpoint is reachable and asserts the
# hard-coded list still matches. The list is hard-coded as well so the gate runs on a machine with
# no checkpoint mounted.
# ------------------------------------------------------------------------------------------------
BF16, FP32 = torch.bfloat16, torch.float32

#: 35B-A3B (H=2048, E=256, I_local=64 at TP=8, padded vocab 248320) and its TP=1 form, which is what
#: the single-GPU oracle gates actually run.
SHAPES_35B = [
    (2048, 1152, BF16, "35B attn.qkv @tp8"),
    (2048, 1544, BF16, "35B gdn.in_proj_qkvzba @tp8"),
    (2048, 31040, BF16, "35B lm_head @tp8 (248320/8)"),
    (2048, 31104, BF16, "35B lm_head @tp8 (248832/8, padded variant)"),
    (2048, 256, FP32, "35B moe.router (fp32, E=256)"),
    (2048, 128, BF16, "35B shexp.fc1 @tp8 (2*I_local)"),
    (2048, 1, BF16, "35B shexp.gate (N=1)"),
    (512, 2048, BF16, "35B gdn.out_proj / attn.o_proj @tp8 (row-parallel)"),
    (64, 2048, BF16, "35B shexp.fc2 @tp8 (K=I_local)"),
    (2048, 9216, BF16, "35B attn.qkv @tp1"),
    (2048, 12352, BF16, "35B gdn.in_proj_qkvzba @tp1"),
    (2048, 1024, BF16, "35B shexp.fc1 @tp1"),
    (2048, 248320, BF16, "35B lm_head @tp1 (full padded vocab)"),
]

#: 9B (H=4096, dense MLP, padded vocab 248320).
SHAPES_9B = [
    (4096, 1280, BF16, "9B attn.qkv @tp8"),
    (4096, 1544, BF16, "9B gdn.in_proj_qkvzba @tp8"),
    (4096, 31040, BF16, "9B lm_head @tp8"),
    (4096, 3072, BF16, "9B mlp.fc1 @tp8 (2*I_local)"),
    (1536, 4096, BF16, "9B mlp.fc2 @tp8 (row-parallel, K=I_local)"),
    (4096, 10240, BF16, "9B attn.qkv @tp1"),
    (4096, 12352, BF16, "9B gdn.in_proj_qkvzba @tp1"),
    (4096, 24576, BF16, "9B mlp.fc1 @tp1"),
    (4096, 248320, BF16, "9B lm_head @tp1 (full padded vocab)"),
]

#: Batched-expert shapes for `bmm_batch_invariant` (aten::bmm). (E_local, M_e, K, N).
BMM_SHAPES = [
    (32, 64, 2048, 128, "35B routed fc1 @ep8 (2*I_local)"),
    (32, 64, 64, 2048, "35B routed fc2 @ep8"),
    (256, 8, 2048, 128, "35B routed fc1 @ep1, decode-shaped"),
    (8, 512, 2048, 128, "35B routed fc1, prefill-shaped"),
]

DECODE_MS = (1, 8, 320, 512)
PREFILL_MS = (1024, 4096)

#: Cap one comparison's output allocation. A [4096, 31040] bf16 output is 254 MiB and we hold two.
_MAX_OUT_ELEMS = 1 << 27


def _bitcmp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Differing BIT PATTERNS. Stronger than torch.equal, which cannot see -0.0 vs +0.0."""
    w = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return int((a.view(w) != b.view(w)).sum().item())


def _population(kind, M, K, N, dtype, dev):
    """(a, b) for one input population, in the PRODUCTION layout: b == W.t(), i.e. K-contiguous."""
    if kind == "normal":
        a = torch.randn(M, K, device=dev, dtype=dtype) * 0.05
        W = torch.randn(N, K, device=dev, dtype=dtype) * 0.05
    elif kind == "underflow":
        # Products land in the subnormal/zero region, where two kernels that disagree at all
        # disagree here first.
        a = torch.randn(M, K, device=dev, dtype=dtype) * (2.0**-9)
        W = torch.randn(N, K, device=dev, dtype=dtype) * (2.0**-9)
    elif kind == "signed_zero":
        a = torch.randn(M, K, device=dev, dtype=dtype) * 0.05
        W = torch.randn(N, K, device=dev, dtype=dtype) * 0.05
        # Exact zeros of both signs, so a sign-of-zero divergence has somewhere to appear.
        a[::3] = 0.0
        a[1::7] = -0.0
        W[::5] = -0.0
    else:
        raise ValueError(kind)
    return a, W.t()


def _upstream():
    from vllm.model_executor.determinism import batch_invariant as bi

    # If anything in this process already wrapped `matmul_persistent` (mm_tiles / mm_cublaslt), the
    # comparison must use the installed vLLM function from before IsoExec changed it.
    return getattr(bi, "_isoexec_stock_matmul_persistent", None) or bi.matmul_persistent, bi


def _census_shapes():
    """Re-derive the per-rank shapes from the model package, when a checkpoint is reachable.

    A hard-coded shape list is a claim about the model; this turns it into a checked claim. Returns
    None when no checkpoint is mounted, in which case the hard-coded list stands on its own.
    """
    import glob
    import json

    from isoexec.runtimes.trainer_installs import model_gemm_census

    found = {}
    for tag, package, pat in (
        ("35B", "isoexec.models.qwen3_5_moe", "/mnt/local_store/hf/hub/models--Qwen--Qwen3.5-35B-A3B-Base/snapshots/*"),
        ("9B", "isoexec.models.qwen3_5", "/mnt/local_store/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/*"),
    ):
        paths = glob.glob(pat)
        if not paths:
            continue
        with open(f"{paths[0]}/config.json", encoding="utf-8") as fh:
            census = model_gemm_census(package, json.load(fh))
        keys = set()
        for tp in (1, 8):
            for s in census.sites(tp, tp):
                keys.add((s.K, s.N, s.dtype))
        found[tag] = keys
    return found or None


def run(models=("35B", "9B"), verbose=True) -> bool:
    dev = "cuda"
    up_matmul, bi = _upstream()

    prov = V.provenance()
    installed_version = __import__("vllm").__version__
    print(
        f"[MM-VENDOR-BITEQ] IsoExec copy: {prov['project']} {prov['version']} ({prov['commit']}); "
        f"{len(prov['symbols'])} symbols / {prov['vendored_lines']} of {prov['upstream_total_lines']} "
        f"source lines. Comparison reference: installed vLLM {installed_version}",
        flush=True,
    )
    # Reproduce upstream's runtime-configured fp16 tile constant before comparing anything, so the
    # two copies are launched from identical constants and not merely from identical source.
    V.configure_fp16_block_size_n(torch.cuda.current_device())
    if getattr(bi, "_fp16_block_size_n", None) != V._fp16_block_size_n:
        print(
            f"[MM-VENDOR-BITEQ] NOTE _fp16_block_size_n upstream={bi._fp16_block_size_n} "
            f"ours={V._fp16_block_size_n} -- they agree only after enable_batch_invariant_mode() has "
            f"run upstream; fp16 is off every live path on this branch (bf16/fp32 only).",
            flush=True,
        )

    shapes = []
    if "35B" in models:
        shapes += SHAPES_35B
    if "9B" in models:
        shapes += SHAPES_9B

    census = None
    try:
        census = _census_shapes()
    except Exception as e:  # noqa: BLE001 -- a missing checkpoint must not fail the gate
        print(f"[MM-VENDOR-BITEQ] census cross-check unavailable ({type(e).__name__}: {e})", flush=True)
    if census:
        listed = {(K, N, d) for K, N, d, _ in shapes}
        for tag, keys in census.items():
            missing = sorted(k for k in keys if k not in listed)
            print(
                f"[MM-VENDOR-BITEQ] census cross-check {tag}: {len(keys - set(missing))}/{len(keys)} "
                f"live census shapes gated" + (f"; NOT GATED: {missing}" if missing else ""),
                flush=True,
            )
            if missing:
                return False

    torch.manual_seed(0)
    total_cmp = 0
    total_bad = 0
    failures = []

    for K, N, dtype, label in shapes:
        for M in DECODE_MS + PREFILL_MS:
            if M * N > _MAX_OUT_ELEMS:
                continue
            for pop in ("normal", "underflow", "signed_zero"):
                a, b = _population(pop, M, K, N, dtype, dev)
                ref = up_matmul(a, b, bias=None)
                got = V.matmul_persistent(a, b, bias=None)
                bad = _bitcmp(ref, got)
                eq = bool(torch.equal(ref, got))
                total_cmp += 1
                total_bad += bad
                if bad or not eq:
                    failures.append(f"matmul_persistent ({K},{N},{dtype}) {label} M={M} {pop}: {bad} bits, equal={eq}")

                # The wrappers the dispatcher actually reaches, not just the inner kernel.
                if not _bitcmp(V.mm_batch_invariant(a, b), bi.mm_batch_invariant(a, b)) == 0:
                    failures.append(f"mm_batch_invariant ({K},{N}) {label} M={M} {pop}")
                bias = torch.randn(N, device=dev, dtype=dtype) * 0.05
                bad_add = _bitcmp(V.addmm_batch_invariant(bias, a, b), bi.addmm_batch_invariant(bias, a, b))
                total_cmp += 2
                total_bad += bad_add
                if bad_add:
                    failures.append(f"addmm_batch_invariant ({K},{N}) {label} M={M} {pop}: {bad_add} bits")
                del a, b, ref, got, bias
            torch.cuda.empty_cache()
        if verbose:
            mark = "FAIL" if any(label in f for f in failures) else "ok"
            print(f"[MM-VENDOR-BITEQ]   {mark:4s} ({K},{N},{str(dtype).replace('torch.', '')}) {label}", flush=True)

    # aten::bmm -- a different kernel (bmm_kernel), so it needs its own gate, not mm's.
    for E, Me, K, N, label in BMM_SHAPES:
        for pop in ("normal", "underflow"):
            scale = 0.05 if pop == "normal" else 2.0**-9
            a = torch.randn(E, Me, K, device=dev, dtype=BF16) * scale
            b = torch.randn(E, K, N, device=dev, dtype=BF16) * scale
            bad = _bitcmp(V.bmm_batch_invariant(a, b), bi.bmm_batch_invariant(a, b))
            total_cmp += 1
            total_bad += bad
            if bad:
                failures.append(f"bmm_batch_invariant ({E},{Me},{K},{N}) {label} {pop}: {bad} bits")
            del a, b
        torch.cuda.empty_cache()
        if verbose:
            mark = "FAIL" if any(label in f for f in failures) else "ok"
            print(f"[MM-VENDOR-BITEQ]   {mark:4s} bmm ({E},{Me},{K},{N}) {label}", flush=True)

    print(
        f"\n[MM-VENDOR-BITEQ] {total_cmp} comparisons, {total_bad} differing elements "
        f"(bit-pattern, so -0.0 != +0.0), {len(failures)} failing cases.",
        flush=True,
    )
    for f in failures:
        print(f"[MM-VENDOR-BITEQ]   FAIL {f}", flush=True)
    ok = not failures and total_bad == 0
    print(
        f"RESULT: {'PASS' if ok else 'FAIL'}  (IsoExec copy from {prov['commit']} "
        f"== installed vLLM {installed_version} on the tested cases)",
        flush=True,
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="35B,9B")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("RESULT: SKIP (no CUDA)")
        return 0
    return 0 if run(tuple(m.strip() for m in args.models.split(","))) else 1


if __name__ == "__main__":
    sys.exit(main())
