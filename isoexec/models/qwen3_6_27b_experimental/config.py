"""The released Qwen3.6-27B ``config.json``, and the entry point a checkpoint resolves through.

The IMPORTER is the family's (``models/qwen3_5_35b_experimental/config.py``) and this module does
not wrap it with a second reading of anything: ``config_from_hf`` IS that importer. What lives here
is the released ``config.json``, committed so that :func:`config` is reproducible without the
checkpoint on disk and so that the folder's proofs run against the SHIPPED geometry.

Expressed as the checkpoint rather than as a DIFF against the 9B. The incumbent folder describes
the 27B as ``dataclasses.replace`` over the base config, and its own ``config()`` does not do that
either -- it imports the literal, because a derivative whose canonical value came from a diff and
whose real loads came from an importer is two answers to one question. The relationship to the 9B
is real and it is stated in the package docstring; what makes it CHECKABLE is that both folders
call the same importer and compose the same ``Model``, which their tests assert, and not that one
config was spelled as an edit of the other.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..qwen3_5_35b_experimental.config import Qwen35Config, import_hf

#: The model id this folder publishes. ``import_hf`` builds the config's own id from the
#: checkpoint's ``model_type`` and geometry (``qwen3_5/64x5120``); this constant names the FOLDER.
MODEL_ID = "qwen3_6_27b"

#: The gate function this checkpoint declares, and the whole numerics delta from Qwen3.5. Named
#: here so a reader can find it; it is NOT the source of truth -- :func:`config` reads it out of
#: :data:`HF_27B` through the importer, and the folder's tests assert the two agree.
OUT_GATE = "swish"

#: The released ``Qwen/Qwen3.6-27B`` ``config.json``, text half.
HF_27B: dict[str, Any] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_text",
        "attention_bias": False,
        "attn_output_gate": True,
        "output_gate_type": "swish",  # the one numerics delta vs Qwen3.5
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 24,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "use_cache": True,
        "vocab_size": 248320,
    },
}


def config_from_hf(raw: Mapping[str, Any]) -> Qwen35Config:
    """The config for a 27B checkpoint's raw ``config.json`` -- the family importer, unwrapped."""
    return import_hf(raw)


def config() -> Qwen35Config:
    """The config of the released Qwen3.6-27B, read from :data:`HF_27B` through the family importer.

    Built by IMPORTING the committed dict rather than by constructing a :class:`Qwen35Config`
    literal, so that this function and a real checkpoint load cannot disagree: a key the importer
    starts reading differently changes both, and a key it stops accepting refuses here first.
    """
    return import_hf(HF_27B)


__all__ = ["HF_27B", "MODEL_ID", "OUT_GATE", "config", "config_from_hf"]
