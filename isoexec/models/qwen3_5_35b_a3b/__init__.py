"""Qwen3.5 (35B-A3B MoE hybrid and 9B dense hybrid) as unified-model data: config importer,
weights tables, profile. No forward code (lint L1); no import-time side effects (A20).

The folder is ``qwen3_5_35b_a3b`` (not ``qwen3_5``) because the legacy ``models/qwen3_5.py`` module
must keep working and a same-named package would shadow it.
"""

from .config import (
    HF_DIALECT,
    TINY_DENSE_HF,
    TINY_MOE_HF,
    config_from_hf,
    import_hf,
    import_hf_report,
    precision_for,
    tiny_configs,
)
from .profile import CPR_CHUNK_SIZE, MODEL_ID, PROFILE, precision_variants
from .weights import hf_dialect_map, hf_key_to_logical, sub_tensor_table

__all__ = [
    "MODEL_ID",
    "HF_DIALECT",
    "CPR_CHUNK_SIZE",
    "PROFILE",
    "precision_variants",
    "import_hf",
    "import_hf_report",
    "config_from_hf",
    "precision_for",
    "tiny_configs",
    "TINY_MOE_HF",
    "TINY_DENSE_HF",
    "hf_dialect_map",
    "hf_key_to_logical",
    "sub_tensor_table",
]
