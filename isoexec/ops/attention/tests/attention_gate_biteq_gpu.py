"""The bitwise gate that licenses the vendored output gate: our copy == megatron's, real geometry.

kernel-ownership.md §5.5 moves `attention.gate` off the Megatron method into `ops/attention`, "gated
against the current bindings". This is that gate.

WHAT IS COMPARED. `attention_gate.attention_gate_sigmoid` -- the binding after the swap -- against a
faithful reconstruction of the binding BEFORE it: the former trainer `attention_gate_megatron` binding,
i.e. the same `[T, 1, hq*dv]` thd view around `megatron.core.transformer.attention.Attention.
_apply_output_gate`. Reconstructed rather than imported, so the gate keeps working after the host
stops importing megatron -- which is the point of the change.

AND THE SWISH ARM, which is not vendored: `attention_gate_swish` moved out of the host unchanged, so
it is gated against the literal expression that used to live there. A move with no diff should be
provable, not asserted.

REAL GEOMETRY. The gate is elementwise over (token, head, dim), so what varies is the per-rank width
`hq * v_head_dim` and the token count:

  * 35B-A3B: v_head_dim 256, 16 query heads -> 4096 wide at TP=1 (what the single-GPU oracle gates
    run), 1024 at TP=4 (trainer), 512 at TP=8 (engine). 10 softmax layers of 40.
  * the tiny oracle: v_head_dim 64, 4 query heads -> 256 wide, and 128 at TP=2.

PREFILL AND DECODE. T in {1, 2, 4} decode, T in {7, 64, 128, 129, 4096} prefill. Elementwise ops are
batch-invariant by construction, and this is where that gets checked rather than assumed --
including under `torch.compile`, whose generated kernel is chosen per shape.

INPUT POPULATIONS. Four on EACH side independently (output and gate), because the fp32 sigmoid and
the bf16 round fail differently: normals, a subnormal-driving population, a large-magnitude
population (where `sigmoid` saturates to exactly 1.0 and the product must round like a plain cast),
and a signed-zero population.

HOW IT IS COMPARED. `torch.equal` AND a raw bit-pattern comparison (`torch.equal` calls
-0.0 == +0.0). Zero differing elements is the pass condition.

NEGATIVE CONTROLS (`--negative-controls`), and one of them is the finding that shaped this vendoring:

  * THE UNDECORATED TRANSCRIPTION MUST DIFFER. `x * torch.sigmoid(gate.float())` written as a plain
    eager function is NOT bitwise equal to mcore's `@jit_fuser`-decorated method: inductor's sigmoid
    and ATen's disagree by one ulp on a small fraction of inputs. This control asserts the
    disagreement is still there, because the day it disappears is the day the `torch.compile`
    decoration stops being load-bearing -- and if it is ever silently REVERSED (our copy losing its
    decorator) this is the check that says so on real geometry.
  * a one-ulp perturbation, and a sign-of-zero-only difference `torch.equal` cannot see.

Run: one GPU, as a file.
    python -m isoexec.ops.attention.tests.attention_gate_biteq_gpu
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F

from isoexec.ops.attention import attention_gate as V

BF16 = torch.bfloat16

#: (label, hq, v_head_dim). Per-rank query-head counts, which is what a real forward passes.
GEOMETRIES = [
    ("35B tp1  (oracle)", 16, 256),
    ("35B tp4  (trainer)", 4, 256),
    ("35B tp8  (engine)", 2, 256),
    ("tiny tp1 (oracle)", 4, 64),
    ("tiny tp2", 2, 64),
]

DECODE_T = (1, 2, 4)
PREFILL_T = (7, 64, 128, 129, 4096)
POPULATIONS = ("normal", "subnormal", "large", "signed_zero")

_INT_OF = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(_INT_OF[t.dtype])


def _bitdiff(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.shape != b.shape or a.dtype != b.dtype:
        return max(a.numel(), b.numel())
    return int((_bits(a) != _bits(b)).sum().item())


def _population(shape, dtype, pop: str, dev, gen) -> torch.Tensor:
    base = torch.randn(shape, device=dev, dtype=torch.float32, generator=gen)
    if pop == "normal":
        return base.to(dtype)
    if pop == "subnormal":
        return (base * 2.0**-120).to(dtype)
    if pop == "large":
        # sigmoid saturates to exactly 1.0 / 0.0 here; the product must round like a plain cast.
        return (base * 1.0e4).to(dtype)
    if pop == "signed_zero":
        z = torch.zeros(shape, device=dev, dtype=torch.float32)
        z.view(-1)[::2] = -0.0
        z.view(-1)[1::4] = base.view(-1)[1::4]
        return z.to(dtype)
    raise ValueError(pop)


def _megatron_binding():
    """The binding as it was: the former trainer `attention_gate_megatron` binding, rebuilt around mcore."""
    from megatron.core.transformer.attention import Attention

    def apply(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        T = o.shape[0]
        x = o.reshape(T, 1, -1)
        g = gate.reshape(T, 1, -1)
        y = Attention._apply_output_gate(None, x, g)
        return y.reshape(o.shape)

    return apply


def _host_swish(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The former trainer `attention_gate_swish` binding, verbatim, as it stood before the move."""
    y = o.to(torch.float32) * F.silu(gate.to(torch.float32))
    return y.to(o.dtype)


def _eager_sigmoid_transcription(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The UNDECORATED transcription -- the obvious copy, and the wrong one. See the docstring."""
    T = o.shape[0]
    x = o.reshape(T, 1, -1)
    g = gate.reshape(T, 1, -1).contiguous().view(T, 1, -1)
    y = (x * torch.sigmoid(g.float())).to(o.dtype)
    return y.reshape(o.shape)


def run(verbose: bool = True) -> tuple[bool, int, int, int]:
    dev = "cuda"
    ref_apply = _megatron_binding()
    gen = torch.Generator(device=dev).manual_seed(20260904)
    prov = V.provenance()
    total_cmp = total_bad = 0
    eager_diff_cases = 0
    failures: list[str] = []

    for label, hq, dv in GEOMETRIES:
        for phase, Ts in (("decode", DECODE_T), ("prefill", PREFILL_T)):
            for T in Ts:
                for opop in POPULATIONS:
                    o = _population((T, hq, dv), BF16, opop, dev, gen)
                    for gpop in POPULATIONS:
                        g = _population((T, hq, dv), BF16, gpop, dev, gen)
                        ref = ref_apply(o, g)
                        got = V.attention_gate_sigmoid(o, g)
                        bad = _bitdiff(got, ref)
                        eq = torch.equal(got, ref)
                        finite = bool(torch.isfinite(got).all())
                        total_cmp += 1
                        total_bad += bad
                        if bad or not eq or not finite:
                            failures.append(
                                f"sigmoid {label} {phase} T={T} o={opop} g={gpop}: "
                                f"{bad} bits, torch.equal={eq}, finite={finite}"
                            )
                        # The undecorated transcription, measured on the same inputs. Not a failure
                        # -- it is the evidence that the decorator is part of the schedule.
                        if _bitdiff(_eager_sigmoid_transcription(o, g), ref):
                            eager_diff_cases += 1

                        # The swish arm: a pure move, so it must be bit-identical to the host's.
                        sref = _host_swish(o, g)
                        sgot = V.attention_gate_swish(o, g)
                        sbad = _bitdiff(sgot, sref)
                        total_cmp += 1
                        total_bad += sbad
                        if sbad or not torch.equal(sgot, sref):
                            failures.append(f"swish {label} {phase} T={T} o={opop} g={gpop}: {sbad} bits")
                        del g, ref, got, sref, sgot
                    del o
                torch.cuda.empty_cache()
        if verbose:
            mark = "FAIL" if any(label in f for f in failures) else "ok"
            print(f"[GATE-VENDOR-BITEQ]   {mark:4s} {label} width={hq * dv}", flush=True)

    print(
        f"\n[GATE-VENDOR-BITEQ] {total_cmp} comparisons, {total_bad} differing elements "
        f"(bit-pattern, so -0.0 != +0.0), {len(failures)} failing cases.",
        flush=True,
    )
    print(
        f"[GATE-VENDOR-BITEQ] undecorated eager transcription differs from mcore in "
        f"{eager_diff_cases} of {total_cmp // 2} cases -- this is WHY the copy keeps `@jit_fuser`.",
        flush=True,
    )
    for f in failures:
        print(f"[GATE-VENDOR-BITEQ]   FAIL {f}", flush=True)
    ok = not failures and total_bad == 0
    print(
        f"RESULT: {'PASS' if ok else 'FAIL'}  (vendored attention.gate == megatron-core "
        f"{prov['commit']} bitwise)",
        flush=True,
    )
    return ok, total_cmp, total_bad, eager_diff_cases


def negative_controls(eager_diff_cases: int) -> bool:
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(11)
    ref_apply = _megatron_binding()
    T, hq, dv = 128, 16, 256
    o = _population((T, hq, dv), BF16, "normal", dev, gen)
    g = _population((T, hq, dv), BF16, "normal", dev, gen)
    ref = ref_apply(o, g)
    got = V.attention_gate_sigmoid(o, g)

    checks = []
    pert = got.clone()
    pert.view(-1)[0] = (pert.view(-1)[0].view(torch.int16) + 1).view(torch.bfloat16)
    checks.append(("one-ulp perturbation", _bitdiff(pert, ref) == 1 and not torch.equal(pert, ref)))

    zr = torch.zeros_like(ref)
    zg = torch.zeros_like(ref)
    zg.view(-1)[0] = -0.0
    checks.append(("signed-zero-only difference", torch.equal(zg, zr) and _bitdiff(zg, zr) == 1))

    checks.append(
        (
            "undecorated eager transcription differs from mcore (the decorator is load-bearing)",
            eager_diff_cases > 0,
        )
    )
    # The swish arm is a different FUNCTION, not a different rounding: it must not match the sigmoid.
    checks.append(("swish != sigmoid", _bitdiff(V.attention_gate_swish(o, g), ref) > 0))
    checks.append(("baseline still clean", _bitdiff(got, ref) == 0))

    ok = all(v for _n, v in checks)
    for name, v in checks:
        print(f"[GATE-VENDOR-BITEQ] negative control {'DETECTED' if v else 'MISSED  '}  {name}", flush=True)
    print(f"NEGATIVE CONTROLS: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--negative-controls", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("RESULT: SKIP (no CUDA)")
        return 0
    ok, _c, _b, eager_diff = run()
    if args.negative_controls:
        ok = negative_controls(eager_diff) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
