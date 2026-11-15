"""Declarations for the installed batch-invariant GEMM providers, without a general bitwise twin claim:
Triton and cuBLASLt are different recipes. The one class here is the Triton kernel's dense BF16 program on
Hopper, which ``mm_sm90`` also computes (``mm_sm90/spec.py``).
mm_tiles changes output tiling only; the installed provider determines implementation identity."""

from __future__ import annotations

from isoexec.core.registry import ImplSpec
from isoexec.ops.mm.mm_sm90.spec import IMPLS as _MM_SM90_IMPLS
from isoexec.ops.mm.mm_sm90.spec import TWIN_CLASS as _SM90_WGMMA

_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (
    # The vendored batch-invariant Triton matmul; the default provider on both sides.
    ImplSpec(op="mm", impl_id="triton_batch_invariant", version=1, supported_archs=_SM90, twin_class=_SM90_WGMMA),
    # The pinned non-split-K cuBLASLt driver, admitted per shape (ops/mm/mm_cublaslt.py).
    ImplSpec(op="mm", impl_id="cublaslt_pinned", version=1, supported_archs=_SM90),
) + _MM_SM90_IMPLS


from isoexec.ops.mm.mm_sm100.spec import IMPLS as _SM100_IMPLS

IMPLS += _SM100_IMPLS
