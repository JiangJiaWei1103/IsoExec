"""GLM-4.7-Flash model construction and deployment metadata. Family-native configuration builds the
model; schema configuration supplies precision, checkpoint and coverage metadata.
"""
from isoexec.models.glm4_7_flash.config import config_from_hf, import_hf, import_hf_report
from isoexec.models.glm4_7_flash.weights import hf_dialect_map, hf_value_transforms, hf_key_to_logical
from isoexec.models.precision import ForwardPrecision

precision_variants = {
    name: {"*": ForwardPrecision(gemm_impl=impl),
           "logprobs.head": ForwardPrecision(gemm_impl=impl, boundary_out_dtype="fp32")}
    for name, impl in (("bf16_cublaslt", "cublaslt_pinned"), ("bf16", "triton_batch_invariant"))
}


# Construction uses family-native configuration; schema metadata remains available above.
from isoexec.models.glm4_7_flash.model import Model
from isoexec.models.glm4_7_flash.component_config import import_hf as model_config_from_hf


__all__ = ['Model', 'model_config_from_hf', 'config_from_hf', 'import_hf', 'import_hf_report', 'precision_variants', 'hf_dialect_map', 'hf_value_transforms', 'hf_key_to_logical']
