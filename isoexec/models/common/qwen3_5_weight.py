"""HF checkpoint names and packed-projection transforms for the text decoder."""

from torch.nn.modules.module import Module
from torch.nn import ModuleList


import torch

from isoexec.model.v2.weights import WeightMap, WeightRef
from isoexec.model.v2.weight_recipes import WeightRecipe, select_rows, select_interleaved_rows
from isoexec.nn import Attention, GDN, LMHead, MLP, MoE
from .qwen3_5_expert_weights import expert_projection


def _zero_centered(weight: torch.Tensor) -> torch.Tensor:
    # GDN's HF gated RMSNorm stores gamma; the component holds gamma - 1.
    return weight.float() - 1.0


def weight_map(model: Module) -> WeightMap:
    head, layers = model.get_submodule("head"), model.get_submodule("layers")
    if not isinstance(head, LMHead) or not isinstance(layers, ModuleList):
        raise TypeError("Qwen checkpoint mapping requires an LMHead and a decoder ModuleList")
    prefix = "model.language_model."
    mapping: dict[str, str | WeightRef | WeightRecipe] = {"embed.weight": prefix + "embed_tokens.weight",
                                                        "norm.weight": prefix + "norm.weight"}
    if not head.tied:
        mapping["head.weight"] = "lm_head.weight"
    for index, block in enumerate[Module](layers):
        local, hf = f"layers.{index}.", f"{prefix}layers.{index}."
        mapping[local + "attn_norm.weight"] = hf + "input_layernorm.weight"
        mapping[local + "mlp_norm.weight"] = hf + "post_attention_layernorm.weight"
        if isinstance(block.mlp, MLP):
            for role in ("gate", "up", "down"):
                mapping[local + "mlp." + role] = hf + f"mlp.{role}_proj.weight"
        elif isinstance(block.mlp, MoE):
            mlp = block.mlp
            if mlp.ep_range is not None:
                raise ValueError("Collect Qwen expert checkpoint mappings from the global unplaced model")
            mapping[local + "mlp.router.weight"] = hf + "mlp.gate.weight"
            for expert in range(mlp.num_experts):
                for role in ("gate", "up", "down"):
                    key = hf + ("mlp.experts.down_proj" if role == "down" else "mlp.experts.gate_up_proj")
                    mapping[f"{local}mlp.experts.{expert}.{role}"] = expert_projection(
                        key, expert_id=expert, experts=mlp.num_experts, intermediate=mlp.intermediate,
                        hidden=mlp.hidden, role=role)
            if mlp.shared is not None:
                for role in ("gate", "up", "down"):
                    mapping[local + "mlp.shared." + role] = hf + f"mlp.shared_expert.{role}_proj.weight"
                if mlp.shared.expert_gate is not None:
                    mapping[local + "mlp.shared.expert_gate"] = hf + "mlp.shared_expert_gate.weight"
        else:
            raise TypeError(f"Unsupported Qwen3.5 feed-forward module {type(block.mlp).__name__}")
        mixer = block.mixer
        if isinstance(mixer, Attention):
            for role, part in (("q", 0), ("gate", 1)):
                mapping[local + "mixer." + role] = select_interleaved_rows(
                    hf + "self_attn.q_proj.weight", groups=mixer.heads, width=mixer.head_dim, parts=2, part=part,
                )
            for role, name in (("k", "k_proj.weight"), ("v", "v_proj.weight"), ("o", "o_proj.weight"),
                               ("q_norm", "q_norm.weight"), ("k_norm", "k_norm.weight")):
                mapping[local + "mixer." + role] = hf + "self_attn." + name
        elif isinstance(mixer, GDN):
            offset = 0
            for role, size in (("q", mixer.key_dim), ("k", mixer.key_dim), ("v", mixer.value_dim)):
                mapping[local + "mixer." + role] = select_rows(
                    hf + "linear_attn.in_proj_qkv.weight", offset=offset, count=size)
                offset += size
            for role, name in (("z", "in_proj_z.weight"), ("alpha", "in_proj_a.weight"),
                               ("beta", "in_proj_b.weight"), ("conv_w", "conv1d.weight"),
                               ("A_log", "A_log"), ("dt_bias", "dt_bias"), ("o", "out_proj.weight")):
                mapping[local + "mixer." + role] = hf + "linear_attn." + name
            mapping[local + "mixer.out_norm"] = WeightRef(hf + "linear_attn.norm.weight", _zero_centered)
        else:
            raise TypeError(f"Unsupported Qwen3.5 mixer {type(mixer).__name__}")
    return WeightMap(mapping, ignored_prefixes=("model.visual.", "mtp."))


__all__ = ["weight_map"]
