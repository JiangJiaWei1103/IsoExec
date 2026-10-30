"""Map original Qwen1.5-MoE checkpoint tensors to the authored parameter names."""

from isoexec.model.v2.weights import WeightMap

from .model import Qwen2MoeForCausalLM


def weight_map(model: Qwen2MoeForCausalLM) -> WeightMap:
    mapping = {"embed.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
               "head.weight": "lm_head.weight"}
    for index in range(model.config.num_hidden_layers):
        local, hf = f"layers.{index}.", f"model.layers.{index}."
        mapping[local + "attn_norm.weight"] = hf + "input_layernorm.weight"
        mapping[local + "mlp_norm.weight"] = hf + "post_attention_layernorm.weight"
        for role in ("q", "k", "v", "o"):
            mapping[local + "attn." + role] = hf + f"self_attn.{role}_proj.weight"
            if role != "o":
                mapping[local + "attn." + role + "_bias"] = hf + f"self_attn.{role}_proj.bias"
        mapping[local + "mlp.router.weight"] = hf + "mlp.gate.weight"
        for expert in range(model.config.num_experts):
            for role in ("gate", "up", "down"):
                mapping[f"{local}mlp.experts.{expert}.{role}"] = hf + f"mlp.experts.{expert}.{role}_proj.weight"
        for role in ("gate", "up", "down"):
            mapping[local + "mlp.shared." + role] = hf + f"mlp.shared_expert.{role}_proj.weight"
        mapping[local + "mlp.shared.expert_gate"] = hf + "mlp.shared_expert_gate.weight"
    return WeightMap(mapping)
