"""The released Qwen3.5-9B ``config.json``, and the entry point a checkpoint resolves through.

The IMPORTER is the family's (``models/qwen3_5_35b_experimental/config.py``) and this module does
not wrap it with a second reading of anything: ``config_from_hf`` IS that importer, so a real load
of a 9B checkpoint and a real load of a 35B-A3B checkpoint read every shared key through the same
line of code. What lives here is the one thing that is this checkpoint's and not the family's --
the released ``config.json`` -- committed so that :func:`config` is reproducible without the
checkpoint on disk and so that the folder's proofs run against the SHIPPED geometry.

The text half only. The vision tower is recorded as ignored by design by the text-only v1 importer;
see the family module's docstring for why the MRoPE facts are nonetheless kept.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..qwen3_5_35b_experimental.config import Qwen35Config, import_hf

#: The model id this folder publishes. ``import_hf`` builds the config's own id from the
#: checkpoint's ``model_type`` and geometry (``qwen3_5/32x4096``), which is what the fleet's
#: family dispatch reads; this constant names the FOLDER.
MODEL_ID = "qwen3_5_9b"

#: The released ``Qwen/Qwen3.5-9B`` ``config.json``, text half. Every architecture-relevant key the
#: family importer reads is present here exactly as the checkpoint spells it; nothing is normalized
#: on the way in, because the one-way importer is the only thing that is allowed to interpret it.
HF_9B: dict[str, Any] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_text",
        "attention_bias": False,
        "attn_output_gate": True,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 16,
        "num_hidden_layers": 32,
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
    """The config for a 9B checkpoint's raw ``config.json`` -- the family importer, unwrapped."""
    return import_hf(raw)


def config() -> Qwen35Config:
    """The config of the released Qwen3.5-9B, read from :data:`HF_9B` through the family importer.

    Built by IMPORTING the committed dict rather than by constructing a :class:`Qwen35Config`
    literal, so that this function and a real checkpoint load cannot disagree: a key the importer
    starts reading differently changes both, and a key it stops accepting refuses here first.
    """
    return import_hf(HF_9B)


__all__ = ["HF_9B", "MODEL_ID", "config", "config_from_hf"]
