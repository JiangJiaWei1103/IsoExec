"""GLM-4.7-Flash decoder model construction and deployment metadata.

Model uses component_config through model_config_from_hf. Existing config_from_hf
returns schema metadata for published precision, checkpoint vocabulary and build
coverage. Both paths read the same checkpoint; component tests compare them.
"""
from .config import config_from_hf, import_hf, import_hf_report
from .weights import hf_dialect_map, hf_value_transforms, hf_key_to_logical
from ..precision import ForwardPrecision

precision_variants = {
    name: {"*": ForwardPrecision(gemm_impl=impl),
           "logprobs.head": ForwardPrecision(gemm_impl=impl, boundary_out_dtype="fp32")}
    for name, impl in (("bf16_cublaslt", "cublaslt_pinned"), ("bf16", "triton_batch_invariant"))
}


# Construction uses family-native configuration; schema metadata remains available above.
from .model import Model
from .component_config import import_hf as model_config_from_hf


__all__ = ['Model', 'model_config_from_hf', 'config_from_hf', 'import_hf', 'import_hf_report', 'precision_variants', 'hf_dialect_map', 'hf_value_transforms', 'hf_key_to_logical']
