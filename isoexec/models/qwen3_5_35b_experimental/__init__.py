"""Qwen3.5/3.6: the hybrid GDN/attention decoder, as a model module.

Three files and nothing else. ``model.py`` is an ``nn.Module`` composing ``isoexec.nn`` components,
``weights.py`` is the checkpoint mapping, ``config.py`` is the one-way HF importer. There is no
layer table, no operator census, no cache inventory, no shard manifest and no host adapter: the
shared components declare their own tensors, state and effective configuration, and the one
inspection walk a host performs anyway reads them off the constructed model.

THE FAMILY BASE
===============

This folder is named after its base member and serves the whole family, exactly as the incumbent
``models/qwen3_5_35b_a3b`` does: the importer reads ``qwen3_5_moe`` (the 35B-A3B mixture) and
``qwen3_5`` (the 9B and Qwen3.6-27B dense hybrids), and one ``Model`` builds either. The members
differ in the MLP and in nothing else -- same hybrid pattern, same gated GQA, same GDN row, same
zero-centred norms, same MTP policy, same dialect -- so a second folder would have held a second
copy of the importer, the forward and the rename table, and the thing those copies drift about is
how a checkpoint key is read. ``models/qwen3_5_9b_experimental`` and
``models/qwen3_6_27b_experimental`` are this module's Tier-0 clients: a config and an entry point.

Importing this package constructs nothing and touches no device.
"""

from .config import (
    HF_DIALECT,
    MODEL_ID,
    Qwen35Config,
    config_from_hf,
    import_hf,
    import_hf_report,
)
from .model import Model
from .weights import (
    HF_DIALECT_NAME,
    check_dialect_covers,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)

__all__ = [
    "HF_DIALECT",
    "HF_DIALECT_NAME",
    "MODEL_ID",
    "Model",
    "Qwen35Config",
    "check_dialect_covers",
    "config_from_hf",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
    "import_hf",
    "import_hf_report",
]
