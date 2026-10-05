"""Qwen3.5 dense text geometry for the explicit text-only, MTP-off profile."""

from collections.abc import Mapping
from typing import Any

from isoexec.models.common.qwen3_5_config import Qwen35Config
from .qwen3_5_author_config import build_text_config


def build_config(raw_config: Mapping[str, Any]) -> Qwen35Config:
    """Reuse the family dialect validator, excluding the unused MTP architecture.

    Released dense checkpoints may declare MTP rows and a vision tower. This
    author package executes only the text decoder; weight.py names both ignored
    checkpoint namespaces explicitly. The caller's HF document stays unchanged.
    """
    config = build_text_config(raw_config)
    if config.is_moe:
        raise ValueError("Qwen3.5 dense V2 requires the dense text decoder")
    return config


__all__ = ["build_config"]
