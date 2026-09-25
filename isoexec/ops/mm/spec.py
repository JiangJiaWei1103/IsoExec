"""Registry entries for the global matmul op.

``mm`` is the process-global batch-invariant matmul override. Neither impl takes an input: which
provider is installed is not something a caller supplies to the op, it IS the op -- ``mm_impl_id()``
reads the installed provider and returns it as the impl id, so a ``provider`` declaration would
restate the identity the binding already carries. The two impls are deliberately NOT twins: the
pinned cuBLASLt provider is admitted per (K, N) shape on a per-machine self-check, so "cuBLASLt
here, Triton there" is a real bit divergence rather than a member swap. Check 2 catches it through
the impl id and the precision dict's ``gemm_impl``, both read off the installed kernel; the hosts
also record the provider string as report material, which the digest does not read.

``mm_tiles`` is the same op's shape-keyed output-tiling policy (BLOCK_M/BLOCK_N only, K-reduction
order untouched), so it is a property of the kernel, not a second op.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them.
"""

from __future__ import annotations

from ...core.registry import ImplSpec

_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (
    # The vendored batch-invariant Triton matmul; the default provider on both sides.
    ImplSpec(op="mm", impl_id="triton_batch_invariant", version=1, supported_archs=_SM90),
    # The pinned non-split-K cuBLASLt driver, admitted per shape (ops/mm/mm_cublaslt.py).
    ImplSpec(op="mm", impl_id="cublaslt_pinned", version=1, supported_archs=_SM90),
)
