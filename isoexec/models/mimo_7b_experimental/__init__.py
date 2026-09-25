"""MiMo-7B-RL: the dense biased-QKV decoder, as a model module.

Three files and nothing else. ``model.py`` is an ``nn.Module`` composing ``isoexec.nn`` components,
``weights.py`` is the checkpoint mapping, ``config.py`` is the one-way HF importer. There is no
layer table, no operator census, no cache inventory, no shard manifest and no host adapter: the
shared components declare their own tensors, state and effective configuration, and the one
inspection walk a host performs anyway reads them off the constructed model.

This is the SECOND port of the component tier, and it exists to answer whether the tier generalizes
past the architecture it was designed against (``docs/model-module-refactor.md``). What MiMo is and
Qwen3.5-35B-A3B is not: dense rather than a mixture, softmax-only rather than a GDN/attention
hybrid, biased QKV, no q/k norm, no output gate, no MRoPE, no partial rotary, and a PLAIN RMSNorm
that stores gamma rather than ``gamma - 1``. Its MTP head is excluded at import rather than held
unexecuted. Every one of those is a constructor argument or an absence; none of them needed a new
component, a new slot or a branch in the tier -- with exactly one exception, which is recorded in
``tests/test_resolved_ops_cpu.py``: the norm convention this family holds has no resolvable binding
on a non-accelerator host, because ``ops/reference.py`` binds ``norms.rms.*`` to the
zero-centered form only. The composition is right and the placement refuses; that refusal is
correct behaviour over a gap in the reference tier, not a fault of this folder.

This folder is deliberately NOT in ``models/__init__.py::SUPPORTED``: it is a second implementation
of a checkpoint that already has a production entry, and dispatching a real run here is not what it
is for.

Importing this package constructs nothing and touches no device.
"""

from .config import (
    ACTIVATION,
    HF_DIALECT,
    MODEL_ID,
    NORM,
    ROPE_STYLE,
    MiMoConfig,
    config_from_hf,
    import_hf,
    import_hf_report,
)
from .model import Model
from .weights import (
    EXCLUDED_MTP_KEYS,
    HF_DIALECT_NAME,
    check_dialect_covers,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)

__all__ = [
    "ACTIVATION",
    "EXCLUDED_MTP_KEYS",
    "HF_DIALECT",
    "HF_DIALECT_NAME",
    "MODEL_ID",
    "NORM",
    "ROPE_STYLE",
    "MiMoConfig",
    "Model",
    "check_dialect_covers",
    "config_from_hf",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
    "import_hf",
    "import_hf_report",
]
