"""Family-native construction configuration for qwen3_5_9b.

The released checkpoint document is shared with schema metadata. The importer is
the Qwen family importer; the component Model owns the executable architecture.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..qwen3_5_35b_a3b.component_config import Qwen35Config, import_hf

#: The model id this folder publishes. ``import_hf`` builds the config's own id from the
#: checkpoint's ``model_type`` and geometry (``qwen3_5/32x4096``), which is what the fleet's
#: family dispatch reads; this constant names the FOLDER.
MODEL_ID = "qwen3_5_9b"

#: The released ``Qwen/Qwen3.5-9B`` ``config.json``, text half. Every architecture-relevant key the
#: family importer reads is present here exactly as the checkpoint spells it; nothing is normalized
#: on the way in, because the one-way importer is the only thing that is allowed to interpret it.
from .config import HF_9B


def config_from_hf(raw: Mapping[str, Any]) -> Qwen35Config:
    """The config for a 9B checkpoint's raw ``config.json`` -- the family importer, unwrapped."""
    return import_hf(raw)


def config() -> Qwen35Config:
    """The config of the released Qwen3.5-9B, read from :data:`HF_9B` through the family importer.

    Built by IMPORTING the committed dict rather than by constructing a :class:`Qwen35Config`
    literal, so that this function and a real checkpoint load cannot disagree: a key the importer
    starts reading differently changes both, and a key it stops accepting refuses here first.
    """
    return import_hf(HF_9B)


__all__ = ["HF_9B", "MODEL_ID", "config", "config_from_hf"]
