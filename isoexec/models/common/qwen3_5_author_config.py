"""Shared validated text configuration for explicit three-file Qwen packages."""

from collections.abc import Mapping
from typing import Any

from isoexec.models.execution_profile import ExecutionProfile
from .qwen3_5_config import Qwen35Config, import_hf
from .qwen3_5_profile import execution_config_from_hf


def build_text_config(raw: Mapping[str, Any]) -> Qwen35Config:
    return import_hf(execution_config_from_hf(raw, ExecutionProfile(text_only=True, mtp=False)))


__all__ = ["build_text_config"]
