"""The bitwise gate that licenses the vendored RoPE: our copy == megatron's, on the REAL geometry.

kernel-ownership.md §5.5 moves `rope.apply` off the Megatron function into `ops/attention/rope_sm90`, "gated
against the current bindings". This is that gate, and it is what makes the swap boring: while it is
green, replacing megatron's function with ours cannot move a bit of any recorded evidence.

WHAT IS COMPARED. `rope_reference.rope_apply_eager` -- the binding after the swap -- against a
faithful reconstruction of the binding BEFORE it: `runtimes/eager/host.rope_megatron`, i.e. the same
wrapper arithmetic (`cat((freqs,freqs),-1)[:,None,None,:]`, `unsqueeze(1)`, `mscale=1.0`) around
`megatron.core...rope_utils._apply_rotary_pos_emb_bshd`. Reconstructed here rather than imported so
the gate keeps working after the host stops importing megatron, which is the entire point of the
change.

REAL GEOMETRY, NOT A SWEEP. The head counts and rotary widths the two models actually run:

  * 35B-A3B: head_dim 256, `partial_rotary_factor` 0.25 -> rotary_dim 64 (`freqs` 32 wide), 16 query
    heads / 2 KV heads, on 10 softmax layers of 40 (`full_attention_interval` 4). At TP=1 (what the
    single-GPU oracle gates run) and at the TP=4 / TP=8 per-rank head counts the trainer and engine
    run, because a per-rank head count is what a real forward hands this function.
  * the tiny oracle: head_dim 64, rotary_dim 16, 4 query heads / 2 KV heads.
  * one FULL-rotary row per model, where `rotary_dim == head_dim` and upstream's `t_pass` split is
    empty. No shipped config selects it; the binding accepts it, so it is gated rather than assumed.

PREFILL AND DECODE. T in {1, 2, 4} is decode (one token per sequence, and the small batched decodes
the engine runs), T in {7, 64, 128, 129, 4096} is prefill, including the chunk-crossing lengths.

INPUT POPULATIONS. Four, because agreement on well-scaled normals says little about the edges:
`randn` (production-like), a subnormal-driving population, a large-magnitude population, and a
SIGNED-ZERO population -- the rotate-half concatenates `-x2`, so a `-0.0` produced by negation is
exactly the class of divergence a re-derived kernel shows first.

HOW IT IS COMPARED. `torch.equal` (the acceptance condition) AND a raw bit-pattern comparison,
which is strictly stronger: `torch.equal` calls -0.0 == +0.0. Zero differing elements is the pass
condition, never "close".

NEGATIVE CONTROLS. Run with `--negative-controls`: a one-ulp perturbation, a sign-of-zero-only
difference (which `torch.equal` cannot see and the bit column must catch), and the WRONG rotary
style. All three must turn the ledger red; a gate whose failure path is untested is not a gate.

Run: one GPU, as a file.
    python -m isoexec.ops.attention.rope_sm90.tests.rope_vendor_biteq_gpu
"""

from __future__ import annotations

import argparse
import sys

import torch

from isoexec.ops.attention.rope_sm90 import rope_reference as V

BF16, FP16 = torch.bfloat16, torch.float16

#: (label, hq, hk, head_dim, rotary_dim). Per-rank head counts, which is what a forward passes.
GEOMETRIES = [
    ("35B tp1  (oracle)", 16, 2, 256, 64),
    ("35B tp4  (trainer)", 4, 1, 256, 64),
    ("35B tp8  (engine)", 2, 1, 256, 64),
    ("35B tp1  full-rotary", 16, 2, 256, 256),
    ("tiny tp1 (oracle)", 4, 2, 64, 16),
    ("tiny tp1 full-rotary", 4, 2, 64, 64),
]

DECODE_T = (1, 2, 4)
PREFILL_T = (7, 64, 128, 129, 4096)
POPULATIONS = ("normal", "subnormal", "large", "signed_zero")

_INT_OF = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(_INT_OF[t.dtype])


def _bitdiff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Differing ELEMENTS by raw bit pattern. Strictly stronger than torch.equal (-0.0 vs +0.0)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return max(a.numel(), b.numel())
    return int((_bits(a) != _bits(b)).sum().item())


def _population(shape, dtype, pop: str, dev, gen) -> torch.Tensor:
    base = torch.randn(shape, device=dev, dtype=torch.float32, generator=gen)
    if pop == "normal":
        return base.to(dtype)
    if pop == "subnormal":
        # Products of these with cos/sin land in the subnormal region of the accumulation dtype.
        return (base * 2.0**-120).to(dtype)
    if pop == "large":
        return (base * 1.0e4).to(dtype)
    if pop == "signed_zero":
        z = torch.zeros(shape, device=dev, dtype=torch.float32)
        z.view(-1)[::2] = -0.0
        # Half exact signed zeros, half normals, so the rotate-half negation sees both.
        z.view(-1)[1::4] = base.view(-1)[1::4]
        return z.to(dtype)
    raise ValueError(pop)


def _freqs(T: int, rotary_dim: int, dev, gen) -> torch.Tensor:
    """fp32 ANGLES, the way `common/rope.rotary_freqs` builds them: positions x inv_freq.

    Real angles rather than random floats: `torch.cos` of a huge argument is a range-reduction
    problem, and gating on inputs the model cannot produce would be gating the wrong function.
    """
    theta = 1.0e7  # both models' rope_theta
    ar = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=dev)
    inv = 1.0 / (theta ** (ar / rotary_dim))
    positions = torch.arange(T, dtype=torch.float32, device=dev)
    del gen
    return torch.outer(positions, inv)


def _megatron_binding():
    """The binding as it was: `runtimes/eager/host.rope_megatron`, rebuilt around mcore's function.

    Reconstructed, not imported: after the swap the host no longer reaches megatron at all, and a
    gate that imported the host would stop comparing against upstream on the day it mattered.
    """
    from megatron.core.models.common.embeddings.rope_utils import (
        _apply_rotary_pos_emb_bshd,
    )

    def apply(q, k, freqs, *, style: str, rotary_dim: int):
        if freqs.shape[-1] * 2 != rotary_dim:
            raise ValueError("freqs do not match rotary_dim")
        emb = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]
        inter = style == "interleaved"
        q4 = _apply_rotary_pos_emb_bshd(q.unsqueeze(1), emb, rotary_interleaved=inter, mscale=1.0)
        k4 = _apply_rotary_pos_emb_bshd(k.unsqueeze(1), emb, rotary_interleaved=inter, mscale=1.0)
        return q4.squeeze(1), k4.squeeze(1)

    return apply


def run(dtypes=(BF16,), verbose: bool = True) -> tuple[bool, int, int]:
    dev = "cuda"
    ref_apply = _megatron_binding()
    gen = torch.Generator(device=dev).manual_seed(20260904)
    prov = V.provenance()
    total_cmp = total_bad = 0
    failures: list[str] = []

    for label, hq, hk, hd, rot in GEOMETRIES:
        for dtype in dtypes:
            for phase, Ts in (("decode", DECODE_T), ("prefill", PREFILL_T)):
                for T in Ts:
                    freqs = _freqs(T, rot, dev, gen)
                    for style in ("neox", "interleaved"):
                        for pop in POPULATIONS:
                            q = _population((T, hq, hd), dtype, pop, dev, gen)
                            k = _population((T, hk, hd), dtype, pop, dev, gen)
                            rq, rk = ref_apply(q, k, freqs, style=style, rotary_dim=rot)
                            gq, gk = V.rope_apply_eager(q, k, freqs, style=style, rotary_dim=rot)
                            bad = _bitdiff(gq, rq) + _bitdiff(gk, rk)
                            eq = torch.equal(gq, rq) and torch.equal(gk, rk)
                            finite = bool(torch.isfinite(gq).all() and torch.isfinite(gk).all())
                            total_cmp += 2
                            total_bad += bad
                            if bad or not eq or not finite:
                                failures.append(
                                    f"{label} {dtype} {phase} T={T} style={style} {pop}: "
                                    f"{bad} bits, torch.equal={eq}, finite={finite}"
                                )
                            del q, k, rq, rk, gq, gk
                    del freqs
                torch.cuda.empty_cache()
            if verbose:
                mark = "FAIL" if any(label in f for f in failures) else "ok"
                print(f"[ROPE-VENDOR-BITEQ]   {mark:4s} {label} hq={hq} hk={hk} d={hd} rot={rot}", flush=True)

    print(
        f"\n[ROPE-VENDOR-BITEQ] {total_cmp} comparisons, {total_bad} differing elements "
        f"(bit-pattern, so -0.0 != +0.0), {len(failures)} failing cases.",
        flush=True,
    )
    for f in failures:
        print(f"[ROPE-VENDOR-BITEQ]   FAIL {f}", flush=True)
    ok = not failures and total_bad == 0
    print(
        f"RESULT: {'PASS' if ok else 'FAIL'}  (vendored rope == megatron-core {prov['commit']} bitwise)",
        flush=True,
    )
    return ok, total_cmp, total_bad


def negative_controls() -> bool:
    """Three deliberate divergences. Every one must be REPORTED, or the gate proves nothing."""
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(7)
    ref_apply = _megatron_binding()
    T, hq, hk, hd, rot = 64, 16, 2, 256, 64
    freqs = _freqs(T, rot, dev, gen)
    q = _population((T, hq, hd), BF16, "normal", dev, gen)
    k = _population((T, hk, hd), BF16, "normal", dev, gen)
    rq, rk = ref_apply(q, k, freqs, style="neox", rotary_dim=rot)
    gq, gk = V.rope_apply_eager(q, k, freqs, style="neox", rotary_dim=rot)

    checks = []

    # 1. one ulp on one element.
    pert = gq.clone()
    flat = pert.view(-1)
    flat[0] = (flat[0].view(torch.int16) + 1).view(torch.bfloat16)
    checks.append(("one-ulp perturbation", _bitdiff(pert, rq) == 1 and not torch.equal(pert, rq)))

    # 2. sign of zero ONLY: torch.equal is blind, the bit column must not be.
    zr = torch.zeros_like(rq)
    zg = torch.zeros_like(rq)
    zg.view(-1)[0] = -0.0
    checks.append(("signed-zero-only difference", torch.equal(zg, zr) and _bitdiff(zg, zr) == 1))

    # 3. the wrong rotary style is a different function, not a different rounding.
    wq, wk = V.rope_apply_eager(q, k, freqs, style="interleaved", rotary_dim=rot)
    checks.append(("wrong rotary style", _bitdiff(wq, rq) > 0))

    # 4. and the true comparison is still clean, so the controls are measuring the right thing.
    checks.append(("baseline still clean", _bitdiff(gq, rq) == 0 and _bitdiff(gk, rk) == 0))

    ok = all(v for _n, v in checks)
    for name, v in checks:
        print(f"[ROPE-VENDOR-BITEQ] negative control {'DETECTED' if v else 'MISSED  '}  {name}", flush=True)
    print(f"NEGATIVE CONTROLS: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--negative-controls", action="store_true")
    ap.add_argument("--fp16", action="store_true", help="also gate float16 (no shipped config uses it)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("RESULT: SKIP (no CUDA)")
        return 0
    dtypes = (BF16, FP16) if args.fp16 else (BF16,)
    ok, _c, _b = run(dtypes=dtypes)
    if args.negative_controls:
        ok = negative_controls() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
