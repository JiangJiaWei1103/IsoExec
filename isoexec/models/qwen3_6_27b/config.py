"""The canonical `ModelConfig` for Qwen/Qwen3.6-27B, as a derivative of Qwen3.5-9B.

Both entry points use the shared family importer. The explicit swish field selects GDN SiLU;
full attention retains its sigmoid gate.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..qwen3_5_35b_a3b.config import import_hf

MODEL_ID = "qwen3_6_27b"

#: The released `Qwen/Qwen3.6-27B` `config.json`, text half.
HF_27B: dict[str, Any] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_text",
        "attention_bias": False,
        "attn_output_gate": True,
        "output_gate_type": "swish",  # explicit spelling of the GDN SiLU output gate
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


def config_from_hf(raw: Mapping[str, Any]):
    """The canonical config for a 27B checkpoint's raw `config.json`."""
    return import_hf(raw)


def config():
    """The canonical config for the released Qwen3.6-27B."""
    return import_hf(HF_27B)
