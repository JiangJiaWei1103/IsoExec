"""Registry entries for the global matmul op.

``mm`` is the process-global batch-invariant matmul override. Both impls take one pin -- which
provider is actually installed -- because that is the only thing about ``mm`` a HOST decides, and
the two are deliberately NOT twins: the pinned cuBLASLt provider is admitted per (K, N) shape on a
per-machine self-check, so "cuBLASLt here, Triton there" is a real bit divergence rather than a
member swap. Check 2 catches it through the impl id, the ``provider`` pin and the precision dict's
``gemm_impl``, all three of which are read off the installed kernel.

``mm_tiles`` is the same op's shape-keyed output-tiling policy (BLOCK_M/BLOCK_N only, K-reduction
order untouched), so it is a property of the kernel, not a second op.
"""

from __future__ import annotations

from ...core.registry import PER_MODEL, ImplSpec, OpSpec

_SM90 = frozenset({"sm90"})


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="mm")
        # The vendored batch-invariant Triton matmul; the default provider on both sides.
        .add_impl(
            ImplSpec(impl_id="triton_batch_invariant", version=1, supported_archs=_SM90, pins={"provider": PER_MODEL})
        )
        # The pinned non-split-K cuBLASLt driver, admitted per shape (ops/mm/mm_cublaslt.py).
        .add_impl(ImplSpec(impl_id="cublaslt_pinned", version=1, supported_archs=_SM90, pins={"provider": PER_MODEL}))
    )
