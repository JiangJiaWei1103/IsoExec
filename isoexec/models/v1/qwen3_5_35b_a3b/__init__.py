"""V1 construction exports; retain the original Qwen class and config importer."""

from isoexec.models.qwen3_5_35b_a3b import Model, model_config_from_hf

__all__ = ["Model", "model_config_from_hf"]
