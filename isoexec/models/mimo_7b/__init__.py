"""MiMo-7B model construction and deployment metadata. Family-native configuration builds the
model; schema configuration supplies precision, checkpoint and coverage metadata.
"""
from isoexec.models.mimo_7b.config import import_hf, import_hf_report, config_from_hf
from isoexec.models.mimo_7b.weights import hf_dialect_map, hf_value_transforms
from isoexec.models.precision import ForwardPrecision

precision_variants = {
    name: {"*": ForwardPrecision(gemm_impl=impl),
           "logprobs.head": ForwardPrecision(gemm_impl=impl, boundary_out_dtype="fp32")}
    for name, impl in (("bf16_cublaslt", "cublaslt_pinned"), ("bf16_triton", "triton_batch_invariant"))
}


# Construction uses family-native configuration; schema metadata remains available above.
from isoexec.models.mimo_7b.model import Model
from isoexec.models.mimo_7b.component_config import import_hf as model_config_from_hf


__all__ = ['Model', 'model_config_from_hf', 'config_from_hf', 'import_hf', 'import_hf_report', 'precision_variants', 'hf_dialect_map', 'hf_value_transforms']
