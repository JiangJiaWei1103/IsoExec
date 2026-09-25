"""GLM-4.7-Flash: the absorbed latent-attention MoE decoder, as a model module.

``model.py`` is an ``nn.Module`` composing ``isoexec.nn`` components, ``weights.py`` is the
checkpoint mapping, ``config.py`` is the one-way HF importer. There is no layer table, no operator
census, no cache inventory, no shard manifest and no host adapter: the shared components declare
their own tensors, state and effective configuration, and the one inspection walk a host performs
anyway reads them off the constructed model.

THE FOURTH FILE, AND WHY IT IS HERE
===================================

``mla.py`` is the one thing this port needed that the three-file shape does not have: an absorbed
multi-head latent attention MIXER, which ``isoexec.nn`` does not ship. It is written to that tier's
component contract -- ``tensor_axes``, ``state_specs``, ``facts``, ``apply_placement``, a closed
slot set -- and it belongs at ``isoexec/nn/mla.py`` beside ``attention.py`` and ``gdn.py``, not in a
model folder. Its module docstring says so, and names the single import that proves it. It is here
because the port was written under a boundary that stopped at ``isoexec/models/``; relocating it
changes one import in ``model.py`` and one in ``weights.py`` and nothing else.

What GLM is that the other ported families are not: MLA rather than grouped-query or gated
delta-net; a decoder with TWO MLP kinds, the first ``first_k_dense_replace`` rows dense and the rest
a 64-expert top-4 mixture; sigmoid routing with a correction bias that steers selection only and a
``routed_scaling_factor`` applied after renormalization; a shared expert with NO gate; a plain-gamma
norm convention; rotary lanes stored as adjacent pairs; and an auxiliary MTP head excluded at import
rather than held. Every one of those except the mixer is a constructor argument or an absence.

Importing this package constructs nothing and touches no device.
"""

from .config import (
    ACTIVATION,
    HF_DIALECT,
    MODEL_ID,
    NORM,
    ROUTING,
    SHARED_EXPERT_GATE,
    GLMConfig,
    config_from_hf,
    import_hf,
    import_hf_report,
)
from .mla import LatentAttention
from .model import Model
from .weights import (
    HF_DIALECT_NAME,
    check_dialect_covers,
    excluded_mtp_keys,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)

__all__ = [
    "ACTIVATION",
    "HF_DIALECT",
    "HF_DIALECT_NAME",
    "MODEL_ID",
    "NORM",
    "ROUTING",
    "SHARED_EXPERT_GATE",
    "GLMConfig",
    "LatentAttention",
    "Model",
    "check_dialect_covers",
    "config_from_hf",
    "excluded_mtp_keys",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
    "import_hf",
    "import_hf_report",
]
