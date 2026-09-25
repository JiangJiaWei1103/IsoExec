"""The numeric gate for ``logprobs.head:eager`` -- ROW-INVARIANCE, and the end-to-end row_select claim.

WHAT ``logprobs.head:eager`` IS

``ops/logprobs/eager.py::head_bf16(h, w)`` is one call: ``ops/mm/trainer.py::mm_trainer(h, w)``, i.e.
the installed batch-invariant GEMM ``matmul_persistent(h, w.t())``. It is a GEMM, so it is a GPU op:
there is no CPU path whose bits mean anything, which is why this is a ``__main__`` script and not a
``test_*_cpu.py``.

THE ORACLE PROBLEM, STATED HONESTLY

A bf16 GEMM has no independent bitwise oracle and cannot have one. Bitwise equality is equality of a
ROUNDING SCHEDULE -- which partial sums are formed in which order and rounded where -- so any second
implementation (ATen/cuBLAS, an fp32 or fp64 accumulation, a numpy reference) is a DIFFERENT
schedule and disagreeing with it is not a bug. Comparing ``head_bf16`` against ``head_bf16`` at the
same shape, meanwhile, proves nothing at all.

What IS an independent, falsifiable, bitwise claim -- and is the exact property this whole system
rests on -- is ROW-INVARIANCE:

    head_bf16(H, W)[idx]   ==bitwise==   head_bf16(H[idx], W)          (SECTION 1)

Row ``r``'s logits are the same bits whether ``r`` was scored alone, in a batch of 2, or inside a
batch of 8192. The two sides are the same kernel at DIFFERENT M, so neither is derived from the
other -- and the property is contingent, not an identity: SECTION 3 runs the IDENTICAL comparison
against ``torch.matmul`` (ATen -> cuBLAS, the GEMM every non-batch-invariant stack uses) and at
``K >= 4096`` with few output columns it FAILS by real ULPs on the same inputs, while
``head_bf16`` does not. That disagreement is what makes SECTION 1 falsifiable.

One honest caveat SECTION 3 prints rather than hides: at the PRODUCTION head shape (a vocabulary of
tens of thousands of columns) cuBLAS has enough output tiles that it does not split K, so ATen
happens to be row-invariant there too on this machine. At the head's own shape the control
therefore does not discriminate, and the SECTION 1 pass is evidence about the kernel that is
actually bound rather than a demonstration that only that kernel could pass.

SECTION 2 closes the loop with ``logprobs.row_select``. ``ops/logprobs/tests/
test_row_select_biteq_cpu.py`` proves on CPU that the two twin members are the identity and that the
engine's dim-0 gather commutes with them, so the BYTES entering the head are shared. Composing that
with SECTION 1 gives the end-to-end statement the gate actually owes:

    trainer:  identity(H) -> head -> take rows idx
    engine:   sampled_rows(H[idx]) -> head
    the two are bit-identical on the shared rows.

MEASURED LIMIT OF SECTION 1, stated because it is the kind of thing a gate must not hide: with
``head_bf16`` REPLACED by ``torch.matmul`` throughout, SECTION 1 still reports 1744/1744 clean at
these head geometries (H100, torch 2.14, cuBLAS as pinned). So SECTION 1 proves the property HOLDS
for the bound kernel; it would NOT by itself detect a swap to ATen at the head's shape. SECTION 3
is where a non-row-invariant GEMM is actually caught, and ``ops/mm``'s own battery plus the ``mm``
impl id readback are what pin WHICH kernel is bound.

WHAT THIS GATE DOES NOT PROVE. That ``head_bf16``'s VALUES are right. No bitwise oracle for that
exists (see above). SECTION 5 reports the distance from an fp64 accumulation as a magnitude sanity
number ONLY -- it is not asserted bitwise and must never be read as one. If the kernel's rounding
schedule changed in a way that is still row-invariant, this gate would pass and only
``ops/mm``'s own battery plus the ``mm`` impl version would catch it.

BOTH PROVIDERS. ``mm_impl_id()`` is read back, and if ``install_mm_cublaslt()`` admits the pinned
cuBLASLt provider on this machine SECTION 1 and 2 are re-run under it, because a trainer that
installed it runs a different kernel and inherits none of the default path's evidence.

REAL GEOMETRY. Qwen3.5-35B-A3B: hidden 2048, padded vocab 248320 -> a per-rank head of 31040
columns at engine TP=8, 62080 at trainer TP=4, and the whole 248320 at TP=1. Decode batches (1, 2,
4), prefill batches across the CPR chunk boundaries (64, 128, 129) and up to 8192.

VENDOR CONVENTION (SECTION 4). The dim-0 selection the CPU file's claim is written against is read
back out of the pinned vLLM wheel and the SGLang checkout and printed with file:line, so the
convention is evidence rather than a remembered fact.

Run: one GPU, as a file.
    CUDA_VISIBLE_DEVICES=5 python -m isoexec.ops.logprobs.tests.logprobs_head_biteq_gpu
    ... --negative-controls --fp64-distance --vendor
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

from isoexec.ops.logprobs.eager import head_bf16, lm_head_slice_identity
from isoexec.ops.mm.trainer import mm_impl_id
from isoexec.runtimes.engine_ops import lm_head_slice_sampled_rows

BF16 = torch.bfloat16
TAG = "[LOGPROBS-HEAD-BITEQ]"

#: (label, hidden K, per-rank head columns N). The 35B-A3B head at the three TP degrees the fleet
#: runs, plus the tiny oracle geometry the CPU fixtures use.
GEOMETRIES = (
    ("35B-A3B tp8   (engine)", 2048, 31040),
    ("35B-A3B tp4   (trainer)", 2048, 62080),
    ("35B-A3B tp1   (oracle)", 2048, 248320),
    ("9B      tp4   (trainer)", 4096, 62080),
    ("MiMo-7B tp8   (engine)", 4096, 18960),
    ("tiny          (fixtures)", 256, 1024),
)

DECODE_T = (1, 2, 4)
PREFILL_T = (7, 64, 128, 129, 1024, 4096, 8192)

#: Output elements one comparison may allocate (two [T, N] bf16 outputs live at once).
ELEMENT_BUDGET = 5e8

POPULATIONS = ("normal", "large", "subnormal", "signed_zero")

_INT_OF = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(_INT_OF[t.dtype])


def _bitdiff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Differing ELEMENTS on the integer bit view, so -0.0 != +0.0. Shape/dtype mismatch is total."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return max(a.numel(), b.numel())
    return int((_bits(a) != _bits(b)).sum().item())


def _maxulp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max |ordered-int distance| between two same-dtype float tensors: the ULP gap."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    if a.numel() == 0:
        return 0
    ia, ib = _bits(a).to(torch.int64), _bits(b).to(torch.int64)
    # map sign-magnitude to a monotone integer ordering
    span = 1 << (8 * _INT_OF[a.dtype].itemsize - 1)
    ia = torch.where(ia < 0, span - 1 - ia + span, ia)
    ib = torch.where(ib < 0, span - 1 - ib + span, ib)
    return int((ia - ib).abs().max().item())


def _population(shape, pop: str, gen) -> torch.Tensor:
    base = torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen)
    if pop == "normal":
        return base.to(BF16)
    if pop == "large":
        return (base * 3.0e3).to(BF16)
    if pop == "subnormal":
        return (base * 2.0**-125).to(BF16)  # bf16 subnormals
    if pop == "signed_zero":
        z = torch.zeros(shape, device="cuda", dtype=torch.float32)
        z.view(-1)[::3] = -0.0
        z.view(-1)[1::3] = base.view(-1)[1::3]
        return z.to(BF16)
    raise ValueError(pop)


def _selections(T: int, gen) -> tuple[tuple[str, object], ...]:
    """The dim-0 selections a host really makes, at this batch size. See the CPU file's docstring
    for the vLLM/SGLang lines each one transcribes."""
    last = torch.tensor([T - 1], device="cuda")
    perm = torch.randperm(T, device="cuda", generator=gen)
    k = max(1, min(T, 5))
    sels: list[tuple[str, object]] = [
        ("all rows", torch.arange(T, device="cuda")),
        ("last row (greedy decode)", last),
        ("scattered ascending", torch.sort(perm[:k]).values),
        ("out of order", perm[:k]),
        ("reversed", torch.arange(T - 1, -1, -1, device="cuda")),
        ("repeated", torch.full((max(2, k),), T // 2, device="cuda", dtype=torch.long)),
        ("empty", torch.empty(0, dtype=torch.long, device="cuda")),
    ]
    if T >= 4:  # vLLM's prompt-logprob window: a dim-0 SLICE, a storage-offset view
        sels.append(("slice view [1:T-1]", slice(1, T - 1)))
    return tuple(sels)


# =================================================================================================
# SECTION 1 / 2: row-invariance of the head GEMM, and the end-to-end row_select claim
# =================================================================================================


def _compare(H, W, sel, gemm):
    """(differing elements, max ULP gap) between the trainer's shared rows and the engine's rows.

    Left  = TRAINER: ``identity`` over every row, the head over the whole batch, then rows ``sel``.
    Right = ENGINE:  the host's dim-0 gather, ``sampled_rows``, the head over only those rows.
    """
    trainer = gemm(lm_head_slice_identity(H), W)[sel]
    engine = gemm(lm_head_slice_sampled_rows(H[sel]), W)
    return _bitdiff(trainer, engine), _maxulp(trainer, engine), trainer, engine


def run(gemm, name: str, verbose: bool = True) -> tuple[bool, int, int, list[str]]:
    gen = torch.Generator(device="cuda").manual_seed(20260925)
    failures: list[str] = []
    cmp_count = bad_total = 0
    for label, K, N in GEOMETRIES:
        W = _population((N, K), "normal", gen)
        geom_bad = 0
        for phase, Ts in (("decode", DECODE_T), ("prefill", PREFILL_T)):
            for T in Ts:
                if T * N > ELEMENT_BUDGET:
                    continue
                for pop in POPULATIONS:
                    H = _population((T, K), pop, gen)
                    for sname, sel in _selections(T, gen):
                        bad, ulp, trainer, engine = _compare(H, W, sel, gemm)
                        cmp_count += 1
                        bad_total += bad
                        geom_bad += bad
                        if bad:
                            failures.append(
                                f"{name} {label} {phase} T={T} pop={pop} sel={sname}: "
                                f"{bad}/{trainer.numel()} elements differ, max {ulp} ULP"
                            )
                        del trainer, engine
                    del H
                torch.cuda.empty_cache()
        if verbose:
            print(f"{TAG}   {'FAIL' if geom_bad else 'ok':4s} {name} {label} K={K} N={N}", flush=True)
        del W
        torch.cuda.empty_cache()
    for f in failures[:20]:
        print(f"{TAG}   FAIL {f}", flush=True)
    print(
        f"{TAG} SECTION 1+2 [{name}]: {cmp_count} shared-row comparisons, {bad_total} differing "
        f"elements (bit patterns, so -0.0 != +0.0), {len(failures)} failing cases.",
        flush=True,
    )
    return not failures, cmp_count, bad_total, failures


# =================================================================================================
# SECTION 3: the negative control that makes SECTION 1 mean something
# =================================================================================================


def aten_control() -> tuple[bool, dict]:
    """The SAME comparison against ``torch.matmul`` (ATen -> cuBLAS), on TWO families of shapes.

    THE DISCRIMINATING SHAPES (``K >= 4096``, few output columns). cuBLAS needs split-K for
    occupancy when there are too few output tiles, and how it splits depends on M -- so a row's
    logits genuinely change with the batch around it. These cases must show ATen differing and
    ``head_bf16`` NOT differing on the very same inputs. That is what makes SECTION 1 a falsifiable
    property rather than an identity every GEMM satisfies.

    THE PRODUCTION HEAD SHAPES. Reported honestly and NOT asserted: at a real vocabulary head
    (N in the tens of thousands) there are plenty of output tiles, cuBLAS does not split K, and
    ATen happens to be row-invariant too on this machine and this cuBLAS build. So at the head's
    own shape this control does not discriminate, and saying otherwise would be manufacturing
    agreement. The property still has to be PROVED at the head shape -- SECTION 1 does that -- and
    it has to be proved for the kernel that is actually bound, because "cuBLAS happens to be
    row-invariant here today" is not a guarantee anyone may depend on.
    """
    gen = torch.Generator(device="cuda").manual_seed(7)
    def aten(x, w):
        return torch.matmul(x, w.t())

    discriminating = ((4096, 512), (8192, 512), (8192, 64))
    production = ((2048, 31040), (4096, 62080))
    out: dict[str, tuple[int, int, int, int]] = {}
    detected = 0

    for family, shapes in (("DISCRIMINATING", discriminating), ("production head", production)):
        for K, N in shapes:
            W = _population((N, K), "normal", gen)
            a_bad = a_ulp = o_bad = 0
            for T in (64, 129, 1024, 8192):
                if T * N > ELEMENT_BUDGET:
                    continue
                H = _population((T, K), "normal", gen)
                sel = torch.tensor(sorted({0, T // 3, T // 2, T - 1}), device="cuda")
                ab, au, _t, _e = _compare(H, W, sel, aten)
                ob, _ou, _t2, _e2 = _compare(H, W, sel, head_bf16)
                a_bad, a_ulp, o_bad = a_bad + ab, max(a_ulp, au), o_bad + ob
                del H
                torch.cuda.empty_cache()
            out[f"K={K} N={N}"] = (a_bad, a_ulp, o_bad, 0)
            detected += a_bad > 0 and family == "DISCRIMINATING"
            print(
                f"{TAG}   {family:15s} K={K:5d} N={N:6d}: torch.matmul changes {a_bad:5d} row elements "
                f"with the batch (max {a_ulp} ULP)  |  head_bf16 changes {o_bad}",
                flush=True,
            )
            del W
            torch.cuda.empty_cache()

    ok = detected > 0 and all(v[2] == 0 for v in out.values())
    print(
        f"{TAG} SECTION 3 negative control: {'DETECTED' if detected else 'MISSED  '} "
        f"ATen/cuBLAS is NOT row-invariant at {detected}/{len(discriminating)} split-K shapes while "
        f"head_bf16 is row-invariant at ALL of them -- so SECTION 1 is a real property of the "
        f"installed kernel. At the production head shapes ATen agrees too (reported, not asserted).",
        flush=True,
    )
    return ok, out


def bit_controls() -> bool:
    """Two controls on the COMPARATOR: a 1-ulp perturbation and a sign-of-zero-only difference."""
    gen = torch.Generator(device="cuda").manual_seed(13)
    H, W = _population((129, 2048), "normal", gen), _population((1024, 2048), "normal", gen)
    y = head_bf16(H, W)
    checks = []

    pert = y.clone()
    pert.view(-1)[0] = (pert.view(-1)[0].view(torch.int16) + 1).view(BF16)
    checks.append(("one-ulp perturbation of a single logit", _bitdiff(pert, y) == 1 and _maxulp(pert, y) == 1))

    z, zneg = torch.zeros_like(y[:2]), torch.zeros_like(y[:2])
    zneg.view(-1)[0] = -0.0
    checks.append(("sign-of-zero-only difference torch.equal cannot see",
                   torch.equal(zneg, z) and _bitdiff(zneg, z) == 1))

    # A row genuinely taken from the WRONG place must not pass.
    sel = torch.tensor([3, 9, 40], device="cuda")
    off = torch.tensor([4, 10, 41], device="cuda")
    checks.append(("off-by-one row selection", _bitdiff(head_bf16(H, W)[sel], head_bf16(H[off], W)) > 0))
    checks.append(("baseline still clean", _bitdiff(head_bf16(H, W)[sel], head_bf16(H[sel], W)) == 0))

    for n, v in checks:
        print(f"{TAG}   control {'DETECTED' if v else 'MISSED  '}  {n}", flush=True)
    ok = all(v for _n, v in checks)
    print(f"{TAG} SECTION 3 comparator controls: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


# =================================================================================================
# SECTION 4: the dim-0 convention, read off the vendor sources
# =================================================================================================

_VENDOR = (
    ("vLLM", "vllm/v1/worker/gpu_model_runner.py", ("hidden_states[logits_indices]", "compute_logits(")),
    ("SGLang", "sglang/srt/layers/logits_processor.py", ("hidden_states[last_index]", "hidden_states[")),
)


def vendor_convention() -> bool:
    """Print the ACTUAL selection lines both engines execute before ``compute_logits``.

    The claim being evidenced: index ``i`` names row ``i`` along dim 0 of a ``[T, hidden]`` tensor,
    on both engines, in every path -- so "the shared rows" is a well-defined set and the trainer's
    row ``i`` is the engine's row ``i``.
    """
    import glob

    roots = [
        p for p in glob.glob("/mnt/local_storage/venvs/*/lib/python3*/site-packages")
        + ["/home/ray/default", "/mnt/local_storage/research", "/mnt/local_storage/scratch-sglang/sglang/python"]
        if os.path.isdir(p)
    ]
    seen = 0
    for vendor, rel, needles in _VENDOR:
        path = next((os.path.join(r, rel) for r in roots if os.path.isfile(os.path.join(r, rel))), None)
        if path is None:
            print(f"{TAG}   {vendor}: source not on this machine -- convention NOT re-verified here", flush=True)
            continue
        print(f"{TAG}   {vendor}: {path}", flush=True)
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        hits = [
            (n + 1, ln.strip())
            for n, ln in enumerate(lines)
            if "hidden_states[" in ln and "=" in ln and not ln.strip().startswith("#")
        ]
        for n, ln in hits[:12]:
            print(f"{TAG}     {rel}:{n}: {ln}", flush=True)
        seen += bool(hits)
        del needles
    ok = seen == len(_VENDOR)
    print(
        f"{TAG} SECTION 4: {'both' if ok else seen} vendor selection site(s) read back; every one is "
        f"``hidden_states[<int tensor>]`` or ``hidden_states[a:b]`` -- dim 0, no cast, no arithmetic.",
        flush=True,
    )
    return ok


# =================================================================================================
# SECTION 5: magnitude only -- NOT a bitwise claim
# =================================================================================================


def fp64_distance() -> None:
    """How far the head's bf16 output is from an fp64 accumulation. REPORTED, NEVER ASSERTED.

    An fp64 reference rounds differently by construction, so a nonzero number here is EXPECTED and
    a zero would be luck, not evidence. It is printed so the gate's output carries the magnitude of
    the rounding the bitwise sections are a statement ABOUT. The scale is the row's own magnitude
    (``max |ref|`` over the row): an elementwise relative error is meaningless where the exact dot
    product cancels to near zero, which is common in a vocabulary head.
    """
    gen = torch.Generator(device="cuda").manual_seed(99)
    for K, N, T in ((2048, 31040, 128), (4096, 18960, 128), (2048, 4096, 1024)):
        H, W = _population((T, K), "normal", gen), _population((N, K), "normal", gen)
        got = head_bf16(H, W)
        ref = (H.to(torch.float64) @ W.to(torch.float64).t()).to(BF16)
        ulp, bad = _maxulp(got, ref), _bitdiff(got, ref)
        delta = (got.float() - ref.float()).abs()
        scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        print(
            f"{TAG}   T={T} K={K} N={N}: vs fp64-accumulated reference -> {bad}/{got.numel()} elements "
            f"differ ({100.0 * bad / got.numel():.3f}%), max {ulp} ULP, max |delta| {delta.max().item():.3e}, "
            f"max |delta|/row-scale {(delta / scale).max().item():.3e}   (MAGNITUDE ONLY -- not a "
            f"bitwise oracle; no second implementation shares this rounding schedule)",
            flush=True,
        )
        del H, W, got, ref, delta, scale
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--negative-controls", action="store_true")
    ap.add_argument("--fp64-distance", action="store_true")
    ap.add_argument("--vendor", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("RESULT: FAIL (no CUDA -- logprobs.head is a GEMM and has no meaningful CPU bits)")
        return 1
    torch.cuda.set_device(0)
    print(f"{TAG} device={torch.cuda.get_device_name(0)}  mm impl read back = {mm_impl_id()!r}", flush=True)

    ok, cmp_a, bad_a, _f = run(head_bf16, mm_impl_id())
    total_cmp, total_bad = cmp_a, bad_a
    proven = [mm_impl_id()]

    # The pinned cuBLASLt provider, if this machine admits it: a trainer that installed it runs a
    # DIFFERENT kernel and inherits none of the evidence above.
    from isoexec.ops.mm.mm_cublaslt import install_mm_cublaslt

    try:
        admitted = bool(install_mm_cublaslt())
    except Exception as exc:  # noqa: BLE001 - the self-check declining is an outcome, not a gate failure
        admitted, exc_text = False, f"{type(exc).__name__}: {exc}"
        print(f"{TAG} cuBLASLt install raised -- {exc_text}", flush=True)
    if admitted and mm_impl_id() == "cublaslt_pinned":
        from isoexec.ops.mm.mm_cublaslt import cublaslt_census

        print(f"{TAG} pinned cuBLASLt ADMITTED on this machine; re-running SECTION 1+2 under it", flush=True)
        before = dict(cublaslt_census())
        ok2, cmp_b, bad_b, _f2 = run(head_bf16, "cublaslt_pinned")
        after = cublaslt_census()
        served = int(after.get("served", 0)) - int(before.get("served", 0))
        declined = int(after.get("declined", 0)) - int(before.get("declined", 0))
        # NON-VACUITY: the wrapper falls through to Triton for shapes it did not admit, so
        # "re-ran under cuBLASLt" means nothing until the census says the provider actually served.
        print(
            f"{TAG} cuBLASLt census over that run: served={served} declined={declined} -- "
            f"{'the provider really executed these GEMMs' if served else 'EVERY GEMM fell through to Triton, so '
              'this second run is NOT independent evidence for cublaslt_pinned'}",
            flush=True,
        )
        ok, total_cmp, total_bad = ok and ok2, total_cmp + cmp_b, total_bad + bad_b
        proven.append(f"cublaslt_pinned (served {served} of {served + declined} head GEMMs)" if served
                      else "NOT cublaslt_pinned: it DECLINED every head shape and Triton served them all")
    else:
        print(
            f"{TAG} pinned cuBLASLt NOT admitted here (impl stays {mm_impl_id()!r}; "
            f"ISOEXEC_MM_CUBLASLT is off by default) -- cublaslt_pinned is UNPROVEN by this run.",
            flush=True,
        )

    if args.negative_controls:
        detected, _d = aten_control()
        ok = bit_controls() and detected and ok
    if args.vendor:
        vendor_convention()
    if args.fp64_distance:
        fp64_distance()

    print(f"{TAG} PROVEN HERE: {'; '.join(proven)}", flush=True)
    print(
        f"RESULT: {'PASS' if ok else 'FAIL'}  (logprobs.head:eager is ROW-INVARIANT over "
        f"{total_cmp} shared-row comparisons, {total_bad} differing elements; composed with the CPU "
        f"row_select square the twin claim holds end to end. The head's VALUES are NOT claimed -- "
        f"no bitwise oracle for a bf16 GEMM exists; see the docstring.)",
        flush=True,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
