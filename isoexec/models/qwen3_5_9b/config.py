"""The canonical `ModelConfig` for Qwen/Qwen3.5-9B.

The importer is the family's (base folder); this module supplies the checkpoint's facts. Lint L2
permits exactly this import direction: a model folder may import its base's `config` module.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..qwen3_5_35b_a3b.config import import_hf

MODEL_ID = "qwen3_5_9b"

#: The released `Qwen/Qwen3.5-9B` `config.json`, text half (the vision tower is ignored by the
#: text-only v1 importer, which records that in `assumed_defaults`). Committed so `config()` is
#: reproducible without the checkpoint on disk; `config_from_hf` is what a real load uses.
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


def config_from_hf(raw: Mapping[str, Any]):
    """The canonical config for a 9B checkpoint's raw `config.json`."""
    return import_hf(raw)


def config():
    """The canonical config for the released Qwen3.5-9B."""
    return import_hf(HF_9B)
