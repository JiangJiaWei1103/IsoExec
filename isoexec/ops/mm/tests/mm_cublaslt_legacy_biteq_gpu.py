"""The grandfathered exemption, measured: where do ``cublaslt_pinned`` and Triton actually differ?

``mm`` is the one op whose two impls are DELIBERATELY not twins. ``spec.py`` says so outright --
"cuBLASLt here, Triton there" is a real bit divergence rather than a member swap -- and which impl a
process gets is decided at install time, not by the registry: ``install_trainer_kernels()`` flips
production to ``cublaslt_pinned`` and every other process resolves ``triton_batch_invariant``. So
the question "which shapes route where" has a bitwise answer, and the only thing that reports it
today is a banner.

THE GAP THIS CLOSES. ``mm_cublaslt._admit_shapes`` admits a shape two different ways:

  * a DERIVED (census) shape must pass ``_biteq_vs_triton`` -- "where the two kernels happen to
    agree bit for bit, swapping one in cannot move the gate". That is the whole argument for why
    extending the table is bitwise-neutral.
  * the five GRANDFATHERED shapes in ``_LEGACY_CUBLASLT_SHAPES`` are admitted with
    ``require_biteq=False``. They get M-invariance, cross-bucket and determinism, and nothing
    compares them to the kernel they displace.

Those five are not an obscure corner: they are GDN ``in_proj_qkvzba``, GDN ``out_proj`` + attention
``o_proj``, attention ``qkv``, and both shared-expert projections -- i.e. most of what the 35B
actually multiplies. They are therefore the one place a cuBLASLt-vs-Triton bit divergence can enter
a production trainer with no check standing in front of it.

WHAT IS COMPARED. The two providers as a process really gets them, not their internals:
``V.matmul_persistent`` after ``install_mm_cublaslt()`` (what ``ops/mm/trainer.mm_trainer`` calls in
production) against ``V._isoexec_stock_matmul_persistent`` (the vendored Triton kernel every
uninstalled process calls, and the fallthrough for any declined shape). Independent kernels, not one
function against itself.

NON-VACUITY IS THE WHOLE RISK HERE. A declined shape falls through to Triton, so a comparison on a
shape cuBLASLt never served is Triton against Triton -- it would pass while proving nothing. Every
shape's result is therefore gated on ``cublaslt_census()`` showing the ``served`` counter ADVANCED
across the call, and a shape whose counter did not move is a FAILURE, never a pass.

REAL GEOMETRY. The five legacy shapes, at M values that straddle the decode/trainer bucket boundary
the provider pins at 1024: M in {1, 17, 320, 1023, 1024, 8192}.

INPUT POPULATIONS. Four, wider than the admission probe's two: normals, an underflow population at
2**-9 (where two kernels that disagree at all disagree first), a large-magnitude population, and one
carrying signed zeros.

HOW IT IS COMPARED. ``ops/_testing.bitwise_equal`` plus an element count -- integer bit views, never
``allclose`` and never ``torch.equal``, which reports ``-0.0 == +0.0``.

WHAT IS ASSERTED. NOT that the two agree. They are not twins and this file does not pretend
otherwise: it asserts the measured divergence census equals ``RECORDED_DIVERGENCE`` below. Today
that is zero mismatching elements on all five shapes over the whole grid -- so the exemption is not
currently hiding anything -- and if a toolchain bump, a new cuBLASLt algo pin or a Triton change
makes one of them diverge, this fails and names the shape instead of the run drifting quietly.

NEGATIVE CONTROLS (``--negative-controls``): a 1-ulp perturbation of one input element must produce
a non-zero mismatch count, and a deliberately declined shape must be reported as NOT served rather
than silently comparing equal.

Run: one GPU, as a file.
    PYTHONPATH=/path/to/IsoExec python -m isoexec.ops.mm.tests.mm_cublaslt_legacy_biteq_gpu
    ... --negative-controls

EXIT CODE. 0 = the census matches. 1 = it does not, or a shape was never served. 2 = the comparison
could not be made (no CUDA, or the cuBLASLt provider would not install on this node) -- incomplete
is not a pass.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("ISOEXEC_MM_CUBLASLT", "1")

import torch  # noqa: E402

from isoexec.ops._testing import bitwise_equal  # noqa: E402

BF16 = torch.bfloat16
DEV = "cuda"

#: Straddles the provider's decode/trainer M-bucket pin at 1024.
M_VALUES = (1, 17, 320, 1023, 1024, 8192)

POPULATIONS = ("normal", "underflow", "large", "signed_zero")

#: (K, N) -> mismatching elements summed over the whole (M x population) grid, as MEASURED on sm90
#: with the pinned wheels. Zero is a measurement, not an assumption: these five shapes bypass
#: `_biteq_vs_triton`, so nothing else in the tree had ever compared them.
RECORDED_DIVERGENCE: dict[tuple[int, int], int] = {
    (64, 2048): 0,  # shared-expert fc2
    (512, 2048): 0,  # GDN out_proj + attention o_proj
    (2048, 128): 0,  # shared-expert fc1
    (2048, 1024): 0,  # attention qkv
    (2048, 1032): 0,  # GDN in_proj_qkvzba
}


def _draw(rows: int, cols: int, population: str, seed: int) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(rows, cols, device=DEV, dtype=torch.float32, generator=g)
    if population == "underflow":
        x = x * 2.0**-9
    elif population == "large":
        x = x * 8.0
    elif population == "signed_zero":
        mask = torch.randint(0, 3, x.shape, device=DEV, generator=g) == 0
        sign = torch.randint(0, 2, x.shape, device=DEV, generator=g).to(torch.float32) * 2 - 1
        x = torch.where(mask, torch.zeros_like(x) * sign, x)
    else:
        x = x * 0.05
    return x.to(BF16)


def _mismatches(a: torch.Tensor, b: torch.Tensor) -> int:
    if bitwise_equal(a, b):
        return 0
    return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())


def measure_shape(K: int, N: int, *, perturb_ulp: bool = False) -> tuple[int, int, float]:
    """``(mismatching_elements, cublaslt_calls_served, max_abs_diff)`` over the whole grid."""
    from isoexec.ops.mm import mm_batch_invariant as V
    from isoexec.ops.mm.mm_cublaslt import cublaslt_census

    pinned = V.matmul_persistent
    stock = getattr(V, "_isoexec_stock_matmul_persistent", None)
    if stock is None:
        raise RuntimeError("no stock Triton provider recorded; cuBLASLt was never installed over it")

    bad = 0
    worst = 0.0
    served_before = cublaslt_census()["served"]
    for i, M in enumerate(M_VALUES):
        for j, population in enumerate(POPULATIONS):
            seed = K * 7919 + N * 104729 + i * 31 + j
            x = _draw(M, K, population, seed)
            # `mm_trainer(x, w)` calls `matmul_persistent(x, w.t())`, so b is [K, N] stride (1, K).
            b = _draw(N, K, population, seed + 1).t()
            got = pinned(x, b, bias=None)
            if perturb_ulp:
                x = x.clone()
                x.view(torch.int16)[0, 0] += 1
            ref = stock(x, b, bias=None)
            n = _mismatches(ref, got)
            if n:
                worst = max(worst, (ref.float() - got.float()).abs().max().item())
            bad += n
            del x, b, got, ref
    return bad, cublaslt_census()["served"] - served_before, worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--negative-controls", action="store_true")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("INCOMPLETE: no CUDA device; this is a kernel claim and cannot be checked here")
        return 2
    from isoexec.ops.mm.mm_cublaslt import _LEGACY_CUBLASLT_SHAPES, install_mm_cublaslt

    if not install_mm_cublaslt():
        print("INCOMPLETE: the pinned cuBLASLt provider would not install on this node")
        return 2

    if set(RECORDED_DIVERGENCE) != set(_LEGACY_CUBLASLT_SHAPES):
        print(
            "FAIL: the grandfathered shape table moved. "
            f"code={sorted(_LEGACY_CUBLASLT_SHAPES)} recorded={sorted(RECORDED_DIVERGENCE)}. "
            "Re-measure and update RECORDED_DIVERGENCE rather than widening it."
        )
        return 1

    print("cublaslt_pinned vs the vendored Triton it displaces, on the five shapes admitted")
    print(f"without _biteq_vs_triton. Grid: M in {M_VALUES} x {POPULATIONS}.\n")
    failures = []
    for K, N in sorted(RECORDED_DIVERGENCE):
        bad, served, worst = measure_shape(K, N)
        expected = RECORDED_DIVERGENCE[(K, N)]
        tag = f"K={K:5d} N={N:5d}"
        if served <= 0:
            failures.append(f"{tag}: cuBLASLt served 0 calls -- this compared Triton against Triton")
            print(f"  FAIL  {tag}: VACUOUS, cuBLASLt served 0 calls (declined shape?)")
            continue
        if bad != expected:
            detail = f" max|diff|={worst:.6e}" if bad else ""
            failures.append(f"{tag}: {bad} mismatching elements, recorded {expected}{detail}")
            print(f"  FAIL  {tag}: {bad} mismatching elements, recorded {expected}{detail}")
        else:
            print(f"  PASS  {tag}: {bad} mismatching elements (recorded {expected}), "
                  f"{served} cuBLASLt calls served")

    if args.negative_controls:
        print("\n-- negative controls (each MUST report a difference) --")
        K, N = 2048, 1024
        bad, served, _ = measure_shape(K, N, perturb_ulp=True)
        if bad > 0:
            print(f"  PASS  1-ulp input perturbation: {bad} mismatching elements, as required")
        else:
            failures.append("1-ulp perturbation produced no mismatch: the comparison is blind")
            print("  FAIL  1-ulp input perturbation produced NO mismatch -- comparison is blind")
        # A shape the provider declines must be reported as unserved, not as agreement.
        unadmitted = (2048, 4099)
        _bad, served, _ = measure_shape(*unadmitted)
        if served == 0:
            print(f"  PASS  declined shape {unadmitted}: served 0, correctly reported as vacuous")
        else:
            failures.append(f"declined shape {unadmitted} reported {served} served calls")
            print(f"  FAIL  declined shape {unadmitted} reported {served} served calls")

    print(f"\n{len(RECORDED_DIVERGENCE) - len([f for f in failures if f.startswith('K=')])}"
          f"/{len(RECORDED_DIVERGENCE)} shapes match the recorded census")
    for line in failures:
        print("  - " + line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
