"""Family-native construction configuration for qwen3_6_27b.

The released checkpoint document is shared with schema metadata. The importer is
the Qwen family importer; the component Model owns the executable architecture.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from isoexec.models.qwen3_5_35b_a3b.component_config import Qwen35Config, import_hf

#: The model id this folder publishes. ``import_hf`` builds the config's own id from the
#: checkpoint's ``model_type`` and geometry (``qwen3_5/64x5120``); this constant names the FOLDER.
MODEL_ID = "qwen3_6_27b"

#: The gate function this checkpoint declares, and the whole numerics delta from Qwen3.5. Named
#: here so a reader can find it; it is not the source of truth -- :func:`config` reads it out of
#: :data:`HF_27B` through the importer, and the folder's tests assert the two agree.
OUT_GATE = "swish"

#: The released ``Qwen/Qwen3.6-27B`` ``config.json``, text half.
from isoexec.models.qwen3_6_27b.config import HF_27B


def config_from_hf(raw: Mapping[str, Any]) -> Qwen35Config:
    """The config for a 27B checkpoint's raw ``config.json`` -- the family importer, unwrapped."""
    return import_hf(raw)


def config() -> Qwen35Config:
    """Build the named checkpoint configuration through the shared family importer."""
    return import_hf(HF_27B)


__all__ = ["HF_27B", "MODEL_ID", "OUT_GATE", "config", "config_from_hf"]
