"""Compatibility exports for the shared Qwen3.5/3.6 configuration parser."""

from isoexec.models.common.qwen3_5_config import (
    ARCHITECTURES,
    FULL,
    GDN_OUT_NORM,
    HF_DIALECT,
    LINEAR,
    MODEL_ID,
    MODEL_TYPES,
    NORM,
    ROUTING,
    VOCAB_PAD_MULTIPLE,
    Qwen35Config,
    config_from_hf,
    import_hf,
    import_hf_report,
)

__all__ = [
    "ARCHITECTURES",
    "FULL",
    "GDN_OUT_NORM",
    "HF_DIALECT",
    "LINEAR",
    "MODEL_ID",
    "MODEL_TYPES",
    "NORM",
    "ROUTING",
    "VOCAB_PAD_MULTIPLE",
    "Qwen35Config",
    "config_from_hf",
    "import_hf",
    "import_hf_report",
]
