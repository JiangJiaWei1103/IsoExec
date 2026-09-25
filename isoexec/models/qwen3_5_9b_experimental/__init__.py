"""Qwen3.5-9B: the dense sibling of the 35B-A3B, as a model module.

ONE file and nothing else, and that is the finding. ``config.py`` is this checkpoint's
``config.json`` and the entry point a loader resolves through; the ``Model``, the forward and the
checkpoint mapping are ``models/qwen3_5_35b_experimental``'s, imported and re-exported here.

TIER 0, AGAINST THE COMPONENT TIER
==================================

The incumbent folder declares itself Tier 0 -- "no forward code, no novel op" -- and shares the
35B-A3B family importer so that the two cannot drift in how a checkpoint key is read. That decision
was re-taken against the nn tier rather than assumed, and it survives, for a stronger reason than
before.

What the 9B is that the 35B-A3B is not: a DENSE SwiGLU MLP where the base member has a 256-expert
top-8 mixture with a shared expert. That is the entire delta. The hybrid row pattern (three gated
delta-net rows to one softmax row), the gated GQA with its per-head sigmoid gate, the zero-centred
norms, the interleaved MRoPE at partial rotary 0.25, the GDN row's eight tensors and segmented
convolution, the one MTP row held and not executed, and the HF dialect are all the base member's,
unchanged. In the incumbent tier "shared" meant one importer; here it means one importer, one
``Model``, one ``weights.py`` and one set of component declarations -- so the surface on which the
two checkpoints could disagree about a tensor's name, shape, dtype or shard axis is empty by
construction rather than by comparison.

What that costs is one branch in ``model.py::build_mlp`` (``MoE`` or ``MLP``) and one arm in the
importer (``moe_intermediate_size`` or ``intermediate_size``). What a second model folder would have
cost is a second copy of a 40-row hybrid forward, of a 1478-row rename table and of the MTP policy,
none of which differs -- and a copy that does not differ is a copy that will.

So this folder authors NO ``model.py`` and NO ``weights.py``. It publishes the checkpoint and the
entry points, and its ``tests/`` prove the composition against the incumbent oracle for THIS
geometry, which is the part no other folder can prove on its behalf.

Importing this package constructs nothing and touches no device.
"""

from ..qwen3_5_35b_experimental import (
    HF_DIALECT,
    HF_DIALECT_NAME,
    Model,
    Qwen35Config,
    check_dialect_covers,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
    import_hf,
    import_hf_report,
)
from .config import HF_9B, MODEL_ID, config, config_from_hf

__all__ = [
    "HF_9B",
    "HF_DIALECT",
    "HF_DIALECT_NAME",
    "MODEL_ID",
    "Model",
    "Qwen35Config",
    "check_dialect_covers",
    "config",
    "config_from_hf",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
    "import_hf",
    "import_hf_report",
]
