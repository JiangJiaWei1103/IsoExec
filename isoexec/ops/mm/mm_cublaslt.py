"""Optional pinned, non-split-K cuBLASLt provider for bf16 batch-invariant GEMM, installed on both runtimes.
Shape admission checks M-invariance, cross-bucket equality, determinism and capture; census-derived shapes
also require Triton bit equality, while five legacy shapes retain their exemption.
Workspace is allocated before capture, unsupported calls use the existing provider, and admitted-call errors propagate."""

from __future__ import annotations

import functools
import glob
import hashlib
import os
import pathlib
import tempfile
from typing import Any, cast

import torch

from isoexec.core.paths import cuda_toolkit_dirs, user_cache_dir
from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm import mm_runtime_seam as seam

_HERE = pathlib.Path(__file__).parent
_LOG_ONCE = False
_WRAPPER = None  # stable identity of OUR installed wrapper (for true idempotency).

# An implementation ID proves binding, while served > 0 proves execution.
# Ineligible shapes fall through to Triton; errors from admitted calls propagate.
_STATS = {"served": 0, "declined": 0}

# Five legacy (K,N) keys require soundness checks only; derived shapes also require Triton bit equality.
_LEGACY_CUBLASLT_SHAPES: set[tuple[int, int]] = {
    (2048, 1032),  # GDN in_proj_qkvzba   (N=1032)
    (512, 2048),  # GDN out_proj + attn o_proj  (two sites, one shape)
    (2048, 1024),  # attn qkv             (N=1024)
    (2048, 128),  # shared-expert fc1    (N=128)
    (64, 2048),  # shared-expert fc2    (K=64)
}

# The parallelisms a census is instantiated over. Wider than any one recipe on purpose, and taken as
# a union rather than per-process: the trainer and engine run at different TP, and a per-process
# table would give the two runtimes different tables.
_CENSUS_TPS = (1, 2, 4, 8)
_CENSUS_ETPS = (1, 2, 4, 8)

# Per-shape bring-up budget includes the vocabulary weight and trainer-bucket floor M=1024.
# The 4 GiB limit covers current censuses; probes release temporary stages before the next.
# Keep the budget common to both runtimes so admission cannot split by process.
_PROBE_BUDGET_BYTES = 4 * (1 << 30)

# Margin for provider scratch beyond the tensors counted by _probe_bytes; GPU tests check the bound.
_PROBE_SLACK = 1.25


def _probe_bytes(K: int, N: int) -> int:
    """Bound peak self-check bytes for (K,N), taking the maximum of sequential soundness and bit-equality stages.
    Include bf16 weights, inputs and live outputs, int8 comparison masks and provider scratch slack;
    the [N,K] weight dominates wide vocabulary probes."""
    m_tr = _trainer_probe_m(N)
    bf16 = 2
    weight = bf16 * N * K
    soundness = weight + bf16 * (3 * 320 * N + m_tr * N + m_tr * K + 338 * K) + 320 * N
    biteq = weight + bf16 * (m_tr * K + 2 * m_tr * N) + m_tr * N
    return int(_PROBE_SLACK * max(soundness, biteq))


# The live shape set: legacy union the census shapes that passed every gate. Empty until install, so
# an un-installed provider can never claim a shape.
_ADMITTED: set[tuple[int, int]] = set()
_CENSUS_SITES: dict[tuple[int, int], str] = {}  # (K, N) -> site name, for the banner
_DROPPED: list[str] = []  # human-readable reasons, for the banner


def _publish_library_link(destination: pathlib.Path, target: str) -> None:
    """Publish a linker alias without an absent-link window for concurrent workers."""
    with tempfile.TemporaryDirectory(prefix=".link-", dir=destination.parent) as staging:
        link = pathlib.Path(staging) / destination.name
        link.symlink_to(target)
        os.replace(link, destination)


@functools.lru_cache(maxsize=1)
def _ext():
    """JIT-load the C++ driver."""
    from torch.utils.cpp_extension import load

    inc: list[str] = []
    lib: list[str] = []
    rpath: list[str] = []
    for base in (
        pathlib.Path(torch.__file__).parent.parent / "nvidia" / "cu13",
        pathlib.Path(torch.__file__).parent.parent / "nvidia" / "cublas",
        *cuda_toolkit_dirs(),  # after the wheel dirs, so a cu13 wheel wins over a system toolkit
    ):
        if (base / "include" / "cublasLt.h").exists():
            inc.append(str(base / "include"))
        for sub in ("lib", "lib64"):
            if list((base / sub).glob("libcublasLt.so*")):
                lib.append(str(base / sub))
                rpath.append(str(base / sub))

    # The wheel ships versioned libs (libcublasLt.so.13) but -lcublasLt needs an unversioned soname,
    # so stage symlinks in a shim dir and rpath the real dirs for load time.
    shim = pathlib.Path(_build_dir()) / "libshim"
    shim.mkdir(parents=True, exist_ok=True)
    ldflags: list[str] = []
    for nm in ("cublasLt", "cublas"):
        hits: list[str] = []
        for d in lib:
            hits += sorted(glob.glob(str(pathlib.Path(d) / f"lib{nm}.so*")))
        if hits:
            dst = shim / f"lib{nm}.so"
            _publish_library_link(dst, hits[0])
    ldflags.append(f"-L{shim}")
    ldflags += [f"-Wl,-rpath,{p}" for p in rpath]
    ldflags += ["-lcublasLt", "-lcublas"]

    return load(
        name="isoexec_mm_cublaslt",
        sources=[str(_HERE / "csrc" / "cublaslt_pinned.cpp")],
        extra_include_paths=inc,
        extra_ldflags=ldflags,
        extra_cflags=["-O3"],
        build_directory=_build_dir(),
        verbose=bool(os.environ.get("ISOEXEC_MM_CUBLASLT_VERBOSE")),
    )


def _build_dir() -> str:
    # Independent checkouts must never overwrite each other's loaded extension. Including source
    # bytes also isolates revisions in one checkout without changing the pinned kernel itself.
    source = (_HERE / "csrc" / "cublaslt_pinned.cpp").resolve()
    key = hashlib.sha256(os.fsencode(_HERE.resolve()) + b"\0" + source.read_bytes()).hexdigest()[:24]
    d = user_cache_dir("isoexec_mm_cublaslt", env="ISOEXEC_MM_CUBLASLT_CACHE") / "ext" / key
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def mm_cublaslt_enabled() -> bool:
    return os.environ.get("ISOEXEC_MM_CUBLASLT", "0") == "1"


def _bitcmp(a: torch.Tensor, b: torch.Tensor) -> int:
    """Count raw-bit mismatches, distinguishing signed zero.
    Use integer torch.equal first to avoid allocating an int64-promoted count mask on the passing path."""
    va = a.view(torch.int16) if a.dtype == torch.bfloat16 else a.view(torch.int32)
    vb = b.view(torch.int16) if b.dtype == torch.bfloat16 else b.view(torch.int32)
    if torch.equal(va, vb):
        return 0
    return int((va != vb).sum().item())


def _trainer_probe_m(N: int) -> int:
    """An M in the trainer bucket (>= 1024) whose ``[M, N]`` output is bounded in memory.

    The check needs a trainer-bucket M, not a large one, and a fixed large M would allocate hundreds
    of MiB per rank at bring-up for the widest census shapes.
    """
    return max(1024, min(8192, (1 << 23) // max(N, 1)))


def _biteq_vs_triton(K: int, N: int) -> tuple[bool, int]:
    """Compare the admitted provider with vendored Triton on two populations in both M buckets.
    Return (bit_equal, mismatching_elements); every census-derived shape requires this gate."""
    stock = getattr(V, "_isoexec_stock_matmul_persistent", None) or V.matmul_persistent
    dev = "cuda"
    bad = 0
    for M in (320, _trainer_probe_m(N)):
        for scale, kind in ((0.05, "randn"), (2.0**-9, "underflow")):
            # The underflow population drives products into the subnormal/zero region, where two
            # kernels that disagree at all will disagree first.
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16).mul_(scale)
            W = torch.randn(N, K, device=dev, dtype=torch.bfloat16).mul_(scale)
            b = W.t()
            ref = stock(x, b, bias=None)
            got = _call(ext_handle(), x, b)
            bad += _bitcmp(ref, got)
            del ref, got, x, W, b
    return bad == 0, bad


_EXT = None


def ext_handle():
    return _EXT


def _self_check_shape(ext, K: int, N: int, *, require_biteq: bool) -> tuple[bool, str]:
    """The three soundness gates for one shape, plus bit-equality when the shape is derived.

      (i)   M-invariance : row 0 of a ``[17, K]`` input == the same row computed as ``[1, K]``.
      (ii)  cross-bucket : decode-pin output == trainer-pin output on identical rows.
      (iii) determinism  : two calls on the same input are bit-equal.
      (iv)  bit-equality vs Triton -- derived shapes only.

    Also confirms via ``probe()`` that each pinned algo is splitk==1 / reduction NONE. Returns
    ``(admitted, reason)``; a rejected shape falls through to Triton and is named in the banner.
    """
    dev = "cuda"
    for bucket in (0, 1):
        _cfg, _tile, _stages, splitk, redsc, found, _x = ext.probe(K, N, bucket)
        if found <= 0 or splitk != 1 or redsc != 0:
            return False, f"bucket{bucket} not a legal pin (found={found} splitK={splitk} red={redsc})"

    W = torch.randn(N, K, device=dev, dtype=torch.bfloat16).mul_(0.05)
    b = W.t()  # production layout: [K, N], stride (1, K)

    x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16).mul_(0.05)
    x17 = torch.randn(17, K, device=dev, dtype=torch.bfloat16).mul_(0.05)
    x17[0] = x1[0]
    if _bitcmp(_call(ext, x1, b)[0], _call(ext, x17, b)[0]) != 0:
        return False, "M-invariance ([1,K] vs row0 of [17,K])"

    m_tr = _trainer_probe_m(N)
    x320 = torch.randn(320, K, device=dev, dtype=torch.bfloat16).mul_(0.05)
    o_dec = _call(ext, x320, b)
    x_tr = torch.randn(m_tr, K, device=dev, dtype=torch.bfloat16).mul_(0.05)
    x_tr[:320] = x320
    o_tr = _call(ext, x_tr, b)
    if _bitcmp(o_dec, o_tr[:320]) != 0:
        return False, f"cross-bucket (decode-pin@320 == trainer-pin@{m_tr} on identical rows)"

    if _bitcmp(_call(ext, x320, b), _call(ext, x320, b)) != 0:
        return False, "determinism (two identical calls)"

    if require_biteq:
        # The soundness stage is done with; freeing it here is what makes `_probe_bytes` the MAX of
        # the two stages rather than their sum, which is the difference between admitting a
        # vocabulary-wide head and refusing it.
        del W, b, x1, x17, x320, o_dec, x_tr, o_tr
        ok, bad = _biteq_vs_triton(K, N)
        if not ok:
            return False, f"NOT bit-equal to Triton ({bad} elements differ) -- derived shapes must be"
    return True, ""


def _self_check(ext) -> bool:
    """All-or-nothing check over the grandfathered shapes, kept for the test batteries; production
    installs go through ``_admit_shapes``."""
    torch.manual_seed(0)
    for K, N in sorted(_LEGACY_CUBLASLT_SHAPES):
        ok, why = _self_check_shape(ext, K, N, require_biteq=False)
        if not ok:
            print(
                f"[ISOEXEC-MM-CUBLASLT] SELF-CHECK FAIL (K={K},N={N}): {why}. "
                "Disabling cuBLASLt provider (Triton fallthrough).",
                flush=True,
            )
            return False
    return True


def _admit_shapes(ext) -> tuple[set, dict, list]:
    """Build the live shape set: grandfathered legacy union derived-and-bit-equal.

    Returns ``(admitted, census_site_names, dropped_reasons)``. Never raises: a census that cannot be
    resolved yields the legacy table plus a banner saying so.
    """
    from isoexec.ops.mm import mm_shapes

    torch.manual_seed(0)
    admitted: set = set()
    dropped: list = []

    for K, N in sorted(_LEGACY_CUBLASLT_SHAPES):
        ok, why = _self_check_shape(ext, K, N, require_biteq=False)
        if ok:
            admitted.add((K, N))
        else:
            dropped.append(f"(legacy {K},{N}): {why}")

    sites: dict = {}
    ctx = mm_shapes.live_context()
    if ctx is not None:
        try:
            census = mm_shapes.census_union(ctx["model_path"], _CENSUS_TPS, _CENSUS_ETPS)
        except Exception as e:  # noqa: BLE001
            census = {}
            dropped.append(f"census unavailable: {type(e).__name__}: {e}")
        for (K, N, dtype), name in sorted(census.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if dtype is not torch.bfloat16:
                continue  # fp32 router / lm_head stay on Triton, by shape, structurally
            if (K, N) in admitted:
                sites[(K, N)] = name
                continue
            nbytes = _probe_bytes(K, N)
            if nbytes > _PROBE_BUDGET_BYTES:
                dropped.append(
                    f"({K},{N}) {name}: self-check probe needs {nbytes / (1 << 20):.0f} MiB > the "
                    f"{_PROBE_BUDGET_BYTES / (1 << 20):.0f} MiB budget (`_PROBE_BUDGET_BYTES`, a "
                    f"constant on purpose -- see its comment) -- NOT a self-check failure, a "
                    f"refusal to spend bring-up memory on a parallelism this process is not running"
                )
                continue
            try:
                ok, why = _self_check_shape(ext, K, N, require_biteq=True)
            except Exception as e:  # noqa: BLE001
                ok, why = False, f"self-check raised {type(e).__name__}: {e}"
            if ok:
                admitted.add((K, N))
                sites[(K, N)] = name
            else:
                dropped.append(f"({K},{N}) {name}: {why}")
    return admitted, sites, dropped


def cublaslt_census() -> dict:
    """``{served, declined}`` for the pinned cuBLASLt provider. ``served > 0`` proves engagement."""
    return dict(_STATS)


def _call(ext, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a:[M,K] @ b:[K,N] via the driver (b is W.t(); pass w=b.t()=[N,K] as the driver expects).

    Admission probes share this primitive. Only the installed forward provider records engagement.
    """
    M, K = a.shape
    N = b.shape[1]
    out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    ext.mm(a if a.is_contiguous() else a.contiguous(), b.t(), out)
    return out


def install_mm_cublaslt(*, require_model_census: bool = False) -> bool:
    """Install pinned cuBLASLt around the current vendored matmul provider; idempotent and default off.
    Enabled installation failures refuse. Both runtimes must install the same composition because admitted legacy shapes need not match Triton.
    Native hosts require a model census; direct kernel tests can exercise the legacy table without one.
    """
    global _LOG_ONCE, _WRAPPER, _EXT, _ADMITTED, _CENSUS_SITES, _DROPPED

    # Install mm_tiles first so cuBLASLt is the outer provider.
    # Do this before the cuBLASLt flag check: mm_tiles has its own independent, idempotent enablement.
    from isoexec.ops.mm.mm_tiles import install_mm_tiles

    install_mm_tiles()

    if not mm_cublaslt_enabled():
        return False

    if require_model_census:
        from isoexec.ops.mm import mm_shapes

        context = mm_shapes.live_context()
        try:
            # Resolve at degree one on both hosts: the installation policy must
            # not depend on their potentially different TP/ETP placements.
            sites = (() if context is None else
                     mm_shapes.census_for(context["model_path"], 1, 1))
            available = any(site.table_candidate and site.dtype is torch.bfloat16 for site in sites)
            reason = "no eligible bf16 GEMM census"
        except Exception as error:
            available, reason = False, f"{type(error).__name__}: {error}"
        if not available:
            if getattr(V.matmul_persistent, "_isoexec_cublaslt", False):
                raise RuntimeError("Cannot select an uncensused model after cuBLASLt installation; "
                                   "construct it in a fresh worker")
            # An unrelated legacy shape table is not evidence that this model
            # executes cuBLASLt. Keep the actual fallback as the bound provider.
            print(f"[ISOEXEC-MM-CUBLASLT] keeping triton_batch_invariant: {reason}", flush=True)
            return False

    # Idempotency by stable identity: a no-op when our exact wrapper is already the outermost
    # binding, but re-asserts on top if something has since wrapped over us. Only ever wraps the
    # current top, so the chain cannot grow unboundedly.
    if _WRAPPER is not None and V.matmul_persistent is _WRAPPER:
        return True

    # Build and init the driver (handle + workspace) before any graph capture or hot path.
    try:
        ext = cast(Any, _ext())
        ext.init()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("enabled IsoExec cuBLASLt provider build/init failed") from e

    _EXT = ext

    # Init-time self-check, per shape. Pins both buckets for every candidate so no pinning happens
    # during graph capture later. A shape that fails any gate falls through to Triton; only an empty
    # result refuses installation.
    try:
        admitted, sites, dropped = _admit_shapes(ext)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("enabled IsoExec cuBLASLt provider self-check failed") from e
    finally:
        # The probes are the largest transient allocation this process makes before the model loads
        # (GiB, for a vocabulary-wide head). Hand the blocks back to the driver rather than leaving
        # them in the caching allocator, where they would come off the engine's KV budget.
        torch.cuda.empty_cache()
    for reason in dropped:
        print(f"[ISOEXEC-MM-CUBLASLT] SHAPE DROPPED (fail-closed, Triton fallthrough) {reason}", flush=True)
    if not admitted:
        raise RuntimeError("enabled IsoExec cuBLASLt provider has no admitted shapes; "
                           "no shape passed the self-check")
    _ADMITTED, _CENSUS_SITES, _DROPPED = admitted, sites, dropped

    # The fallthrough is whatever matmul_persistent is right now (the vendored kernel, or
    # mm_tiles' launcher wrapped over it).
    stock = getattr(V, "_isoexec_stock_matmul_persistent", V.matmul_persistent)
    prev = V.matmul_persistent  # <- the fallthrough (order-independent w.r.t. install_mm_tiles)

    from isoexec.ops.mm import mm_shapes

    admitted_local = _ADMITTED  # bind once: the closure must not re-read a module global per call

    def matmul_persistent_cublaslt(a, b, bias=None):
        # Take cuBLASLt only for the exact production case; everything else keeps `prev`.
        if a.dim() == 2 and b.dim() == 2:
            key = (a.shape[1], b.shape[1])
            take = (
                bias is None
                and a.dtype == torch.bfloat16
                and b.dtype == torch.bfloat16
                and key in admitted_local
                and a.stride(1) == 1  # a row-major [M,K]
                and b.stride() == (1, a.shape[1])  # b == W.t(): [K,N] stride (1, K) production layout
            )
            if take:
                # An admitted provider failure must not change the rounding implementation.
                out = _call(ext, a, b)
                _STATS["served"] += 1
                return out
        _STATS["declined"] += 1
        return prev(a, b, bias=bias)

    setattr(matmul_persistent_cublaslt, "_isoexec_cublaslt", True)
    setattr(V, "_isoexec_stock_matmul_persistent", stock)
    V.matmul_persistent = matmul_persistent_cublaslt
    _WRAPPER = matmul_persistent_cublaslt
    # Rebind engine entry points to the installed chain so unscoped calls do not retain upstream routing.
    seam.install_vendored_mm()

    if not _LOG_ONCE:
        _LOG_ONCE = True
        n_legacy = len(_ADMITTED & _LEGACY_CUBLASLT_SHAPES)
        n_derived = len(_ADMITTED) - n_legacy
        print(
            f"[ISOEXEC-MM-CUBLASLT] pinned non-split-K cuBLASLt provider installed for "
            f"{len(_ADMITTED)} bf16 shapes ({n_legacy} legacy/grandfathered + {n_derived} derived "
            f"from the model census): M-buckets probe@512 (decode, M<1024) / probe@8192 (trainer). "
            f"Self-check PASSED per shape (M-invariance + cross-bucket + determinism; derived shapes "
            f"additionally bit-equal to Triton, which is what makes census extension "
            f"bitwise-neutral). {len(_DROPPED)} shape(s) dropped fail-closed. "
            f"Flag ISOEXEC_MM_CUBLASLT=1. The fp32 router and the N=1 gate scalar stay on "
            f"Triton STRUCTURALLY (measured 13-23x worse / no legal algo).",
            flush=True,
        )
        if _CENSUS_SITES:
            print(
                "[ISOEXEC-MM-CUBLASLT] derived shapes: "
                + "  ".join(f"({K},{N}){nm}" for (K, N), nm in sorted(_CENSUS_SITES.items())),
                flush=True,
            )
        mm_shapes.report_install_coverage(
            "MM_CUBLASLT",
            lambda key: (key[0], key[1]) in _ADMITTED and key[2] is torch.bfloat16,
            flag="ISOEXEC_MM_CUBLASLT",
        )
    return True
