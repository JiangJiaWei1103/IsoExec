"""Built-in V2 packages use HF configs and checkpoint conversion APIs.

Each architecture package owns its model and weight mapping. The selected local
directory or Hugging Face snapshot supplies ``config.json`` and safetensors.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from isoexec.compiler.source import ModelSource, ModelSourceError

if TYPE_CHECKING:
    from torch import nn


def build_component_model(source: ModelSource, hf_config: Mapping[str, object]) -> nn.Module:
    """Construct an unplaced V2 model without entering V1 model-folder routing."""
    if not isinstance(source, ModelSource):
        raise TypeError("build_component_model requires a V2 ModelSource; use isoexec.models.v1 for V1 construction")
    return source.build_meta(hf_config)


__all__ = ["ModelSource", "ModelSourceError", "build_component_model"]
