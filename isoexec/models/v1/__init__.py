"""Versioned V1 construction, retaining the original classes and metadata owners.

Existing ``isoexec.models.<family>`` imports remain valid. The packages here
re-export the V1 construction surface without loading a second implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from isoexec.models import (
    FOLDER_SURFACE,
    SUPPORTED,
    ResolutionError,
    build_component_model as _build_component_model,
    component_folder_for as _component_folder_for,
    config_for,
    gemm_census_for,
    precision_for,
    raw_config_for,
    weight_dialect_for,
)

if TYPE_CHECKING:
    from torch import nn


def component_folder_for(raw: Mapping[str, object]) -> str:
    """Resolve a V1 checkpoint to its explicitly versioned construction package."""
    family = _component_folder_for(raw).rsplit(".", 1)[1]
    return f"{__name__}.{family}"


def component_model_for(model_path: str) -> nn.Module:
    """Read a V1 checkpoint config and construct its original model on meta."""
    raw = raw_config_for(model_path)
    return build_component_model(component_folder_for(raw), raw)


def build_component_model(folder: object, hf_config: Mapping[str, object]) -> nn.Module:
    """Construct from either the legacy or versioned V1 package spelling."""
    if not isinstance(folder, str):
        raise ResolutionError(
            "V1 construction requires a package string; use isoexec.models.build_component_model "
            + "for an explicit V2 ModelSource"
        )
    return _build_component_model(folder, hf_config)


__all__ = [
    "FOLDER_SURFACE",
    "ResolutionError",
    "SUPPORTED",
    "build_component_model",
    "component_folder_for",
    "component_model_for",
    "config_for",
    "gemm_census_for",
    "precision_for",
    "raw_config_for",
    "weight_dialect_for",
]
