"""Qwen1.5-MoE-A2.7B text configuration."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Config:
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    rms_norm_eps: float
    rope_theta: float
    router_aux_loss_coef: float


def build_config(raw_config: Mapping[str, Any]) -> Config:
    """Read the released architecture while allowing small dimensions in tests."""
    if raw_config.get("model_type") != "qwen2_moe":
        raise ValueError("Qwen1.5-MoE requires model_type='qwen2_moe'")
    for name, expected in (("norm_topk_prob", False), ("use_sliding_window", False),
                           ("tie_word_embeddings", False), ("decoder_sparse_step", 1),
                           ("hidden_act", "silu"), ("attention_dropout", 0.0)):
        if raw_config.get(name, expected) != expected:
            raise ValueError(f"Qwen1.5-MoE requires {name}={expected!r}")
    if raw_config.get("mlp_only_layers"):
        raise ValueError("Qwen1.5-MoE requires an expert layer in every decoder block")
    config = Config(**{name: raw_config[name] for name in Config.__dataclass_fields__})
    if (min(config.hidden_size, config.vocab_size, config.num_hidden_layers,
            config.num_attention_heads, config.num_key_value_heads, config.moe_intermediate_size,
            config.shared_expert_intermediate_size, config.num_experts, config.num_experts_per_tok) < 1
            or config.hidden_size % config.num_attention_heads
            or config.num_attention_heads % config.num_key_value_heads
            or config.num_experts_per_tok > config.num_experts):
        raise ValueError("Invalid Qwen1.5-MoE dimensions")
    return config
