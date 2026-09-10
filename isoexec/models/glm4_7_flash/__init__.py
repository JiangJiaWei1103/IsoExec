"""GLM-4.7-Flash decoder definition and checkpoint vocabulary."""
from .config import config_from_hf, import_hf, import_hf_report
from .weights import hf_dialect_map, hf_value_transforms, hf_key_to_logical
from ..precision import ForwardPrecision

precision_variants = {
    name: {"*": ForwardPrecision(gemm_impl=impl),
           "logprobs.head": ForwardPrecision(gemm_impl=impl, boundary_out_dtype="fp32")}
    for name, impl in (("bf16_cublaslt", "cublaslt_pinned"), ("bf16", "triton_batch_invariant"))
}
