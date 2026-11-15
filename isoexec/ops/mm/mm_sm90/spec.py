"""What this package declares: a dense MLP's gate and up GEMMs in one launch, a twin of the Triton kernel.

The numerical program of the class, per output element, for BF16 operands and K a multiple of 64: wgmma k16
atoms in ascending K order from a +0 FP32 accumulator, no split K, one round-to-nearest-even to BF16. On Hopper
the vendored Triton kernel (``mm:triton_batch_invariant``, BLOCK_SIZE_K 64) lowers to that program, and
``tests/test_fc1_gate_up_gpu.py`` compares this kernel's raw bits against it. The class says nothing about other
dtypes, and ``cublaslt_pinned`` is a different recipe and not a member.
"""

from __future__ import annotations

from isoexec.core.registry import ImplSpec

IMPL_ID = "cuda_wgmma_gate_up_v1"
TWIN_CLASS = "mm.dense.sm90_wgmma_v1"
PROVIDER = "ops.mm.mm_sm90"

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="mm", impl_id=IMPL_ID, version=1, supported_archs=frozenset({"sm90"}), twin_class=TWIN_CLASS),
)
