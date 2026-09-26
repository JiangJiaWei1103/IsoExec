"""Qwen3.5-9B: the dense sibling of the 35B-A3B, as a model module.

ONE file and nothing else, and that is the finding. ``config.py`` is this checkpoint's
``config.json`` and the entry point a loader resolves through; the ``Model``, the forward and the
checkpoint mapping are ``models/qwen3_5_35b_experimental``'s, imported and re-exported here.

What the 9B is that the 35B-A3B is not: a DENSE SwiGLU MLP where the base member has a 256-expert
top-8 mixture with a shared expert. That is the entire delta -- the hybrid row pattern, the gated
GQA, the zero-centred norms, the interleaved MRoPE, the GDN row, the held MTP row and the HF
dialect are all the base member's, unchanged. Sharing here means one importer, one ``Model``, one
``weights.py`` and one set of component declarations, so the surface on which the two checkpoints
could disagree about a tensor's name, shape, dtype or shard axis is empty by construction rather
than by comparison. It costs one branch in ``model.py::build_mlp`` and one arm in the importer;
a second folder would have cost a second copy of a 40-row hybrid forward, a 1478-row rename table
and the MTP policy, none of which differs -- and a copy that does not differ is a copy that will.

So this folder authors NO ``model.py`` and NO ``weights.py``. Its ``tests/`` prove the composition
against the incumbent oracle for THIS geometry, which is the part no other folder can prove on its
behalf. Importing this package constructs nothing and touches no device.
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
