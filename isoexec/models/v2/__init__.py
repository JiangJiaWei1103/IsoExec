"""Built-in V2 packages use HF configs and checkpoint conversion APIs.

Each architecture package owns its model and weight mapping. The selected local
directory or Hugging Face snapshot supplies ``config.json`` and safetensors.
"""

from isoexec.model.v2 import ModelSource, ModelSourceError

__all__ = ["ModelSource", "ModelSourceError"]
