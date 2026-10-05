"""Qwen3.5/3.6 model construction and deployment metadata. Family-native configuration builds the
model; schema configuration supplies precision, checkpoint and coverage metadata.
"""

from isoexec.models.qwen3_5_35b_a3b.config import (
    HF_DIALECT,
    TINY_DENSE_HF,
    TINY_MOE_HF,
    config_from_hf,
    import_hf,
    import_hf_report,
    precision_for,
    tiny_configs,
)
from isoexec.models.qwen3_5_35b_a3b.profile import CPR_CHUNK_SIZE, MODEL_ID, PROFILE, precision_variants
from isoexec.models.qwen3_5_35b_a3b.weights import hf_dialect_map, hf_key_to_logical, sub_tensor_table

__all__ = [
    "MODEL_ID",
    "HF_DIALECT",
    "CPR_CHUNK_SIZE",
    "PROFILE",
    "precision_variants",
    "import_hf",
    "import_hf_report",
    "config_from_hf",
    "precision_for",
    "tiny_configs",
    "TINY_MOE_HF",
    "TINY_DENSE_HF",
    "hf_dialect_map",
    "hf_key_to_logical",
    "sub_tensor_table",
]


# Construction uses family-native configuration; schema metadata remains available above.
from isoexec.models.qwen3_5_35b_a3b.model import Model
from isoexec.models.common.qwen3_5_config import import_hf as model_config_from_hf
from isoexec.models.common.qwen3_5_profile import execution_config_from_hf

__all__ += ["Model", "model_config_from_hf", "execution_config_from_hf"]
