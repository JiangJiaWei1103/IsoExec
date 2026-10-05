"""Qwen3.5-9B model construction and deployment metadata. Family-native configuration builds the
model; schema configuration supplies precision, checkpoint and coverage metadata.
"""

from isoexec.models.qwen3_5_9b.config import HF_9B, MODEL_ID, config, config_from_hf

__all__ = ["MODEL_ID", "HF_9B", "config", "config_from_hf"]


# Construction uses family-native configuration; schema metadata remains available above.
from isoexec.models.qwen3_5_35b_a3b.model import Model
from isoexec.models.qwen3_5_9b.component_config import import_hf as model_config_from_hf
from isoexec.models.common.qwen3_5_profile import execution_config_from_hf

__all__ += ["Model", "model_config_from_hf", "execution_config_from_hf"]
