"""Qwen3.6-27B: the dense hybrid with the swish output gate, as a model module.

ONE file and nothing else, for the same reason ``models/qwen3_5_9b_experimental`` has one:
``config.py`` is this checkpoint's ``config.json`` and the entry point a loader resolves through,
and the ``Model``, the forward and the checkpoint mapping are
``models/qwen3_5_35b_experimental``'s.

TIER 0, AGAINST THE COMPONENT TIER
==================================

The incumbent folder calls the 27B "a DERIVATIVE of Qwen3.5-9B": same hybrid, same dense SwiGLU,
wider and deeper, with exactly one numerics delta. That decision was re-taken against the nn tier
and it survives -- and the component tier makes the derivative relationship sharper than the
incumbent's could, because what the 27B now shares with the 9B is not a config-shaped diff but the
same ``Model`` class, the same components and the same rename table, driven by a different
``config.json``.

THE ONE DELTA, AND WHY IT IS A FIELD
====================================

The checkpoint declares ``output_gate_type: "swish"`` where every Qwen3.5 checkpoint gates its
attention output by a sigmoid. It rides ``isoexec.nn.Attention(out_gate=...)`` and SELECTS the
``attention.gate`` implementation at placement, so reading that key is what stops the 27B from
executing the 3.5 gate -- a difference that changes every logprob while every shape, every tensor
name and every digest field stays plausible.

That makes the gate the thing this folder's proofs are ABOUT, and it is also where they hit a gap
that is not this folder's to close: ``ops/reference.py`` states one ``attention.gate``
implementation, the sigmoid, and the accelerator family states two. See
``tests/test_resolved_ops_cpu.py``, which proves the gap by name rather than passing over it, and
``tests/test_forward_parity_cpu.py``, which says which stage its bitwise comparison therefore does
NOT cover.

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
from .config import HF_27B, MODEL_ID, OUT_GATE, config, config_from_hf

__all__ = [
    "HF_27B",
    "HF_DIALECT",
    "HF_DIALECT_NAME",
    "MODEL_ID",
    "OUT_GATE",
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
