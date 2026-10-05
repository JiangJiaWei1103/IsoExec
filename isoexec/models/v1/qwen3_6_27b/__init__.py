"""V1 construction exports; retain the original Qwen class and config importer."""

from isoexec.models.qwen3_6_27b import Model, model_config_from_hf

__all__ = ["Model", "model_config_from_hf"]
