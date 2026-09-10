"""MiMo dense decoder definition."""
from .config import import_hf, import_hf_report, config_from_hf
from .weights import hf_dialect_map, hf_value_transforms
from ..precision import ForwardPrecision

precision_variants = {
    name: {"*": ForwardPrecision(gemm_impl=impl),
           "logprobs.head": ForwardPrecision(gemm_impl=impl, boundary_out_dtype="fp32")}
    for name, impl in (("bf16_cublaslt", "cublaslt_pinned"), ("bf16_triton", "triton_batch_invariant"))
}
