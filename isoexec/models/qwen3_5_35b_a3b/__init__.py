"""Qwen3.5/3.6 family model construction and deployment metadata.

Model uses component_config through model_config_from_hf. Existing config_from_hf
returns schema metadata for published precision, checkpoint vocabulary and build
coverage. Both paths read the same checkpoint; component tests compare them.
"""

from .config import (
    HF_DIALECT,
    TINY_DENSE_HF,
    TINY_MOE_HF,
    config_from_hf,
    import_hf,
    import_hf_report,
    precision_for,
    tiny_configs,
)
from .profile import CPR_CHUNK_SIZE, MODEL_ID, PROFILE, precision_variants
from .weights import hf_dialect_map, hf_key_to_logical, sub_tensor_table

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
from .model import Model
from .component_config import import_hf as model_config_from_hf

__all__ += ["Model", "model_config_from_hf"]
