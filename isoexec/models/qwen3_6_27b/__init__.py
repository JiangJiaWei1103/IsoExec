"""Qwen3.6-27B dense hybrid model construction and deployment metadata.

Model uses component_config through model_config_from_hf. Existing config_from_hf
returns schema metadata for published precision, checkpoint vocabulary and build
coverage. Both paths read the same checkpoint; component tests compare them.
"""

from .config import HF_27B, MODEL_ID, config, config_from_hf

__all__ = ["MODEL_ID", "HF_27B", "config", "config_from_hf"]


# Construction uses family-native configuration; schema metadata remains available above.
from ..qwen3_5_35b_a3b.model import Model
from .component_config import import_hf as model_config_from_hf

__all__ += ["Model", "model_config_from_hf"]
