"""Ordinary Qwen text decoder dataflow, with dense or mixture component construction."""

import torch
from torch import nn

from isoexec.nn import Attention, Embedding, GDN, LMHead, MLP, MoE, RMSNorm
from isoexec.schema import SequenceContext
from .qwen3_5_config import Qwen35Config


class Block(nn.Module):
    def __init__(self, config: Qwen35Config, layer_type: str) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(hidden=config.hidden, eps=config.rms_eps)
        if layer_type == "linear_attention":
            self.mixer = GDN(hidden=config.hidden, key_heads=config.key_heads, value_heads=config.value_heads,
                             key_head_dim=config.key_head_dim, value_head_dim=config.value_head_dim,
                             conv_kernel=config.conv_kernel, output_activation=config.gdn_out_gate,
                             eps=config.rms_eps)
        elif layer_type == "full_attention":
            self.mixer = Attention(hidden=config.hidden, heads=config.heads, kv_heads=config.kv_heads,
                                   head_dim=config.head_dim, rope_theta=config.rope_theta,
                                   rotary_fraction=config.partial_rotary, mrope_section=config.mrope_section,
                                   mrope_interleaved=config.mrope_interleaved, out_gate=config.out_gate,
                                   eps=config.rms_eps)
        else:
            raise ValueError(f"Unsupported Qwen3.5 decoder layer {layer_type!r}")
        self.mlp_norm = RMSNorm(hidden=config.hidden, eps=config.rms_eps, role="pre_mlp")
        self.mlp = (MoE(hidden=config.hidden, num_experts=config.num_experts, top_k=config.top_k,
                        intermediate=config.intermediate, routing="softmax_renorm",
                        shared_intermediate=config.shared_intermediate)
                    if config.is_moe else MLP(hidden=config.hidden, intermediate=config.intermediate))

    def forward(self, hidden: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        hidden = hidden + self.mixer(self.attn_norm(hidden), seq)
        return hidden + self.mlp(self.mlp_norm(hidden), seq)


class Model(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        if config.mtp_depth:
            raise ValueError("This authored Qwen decoder requires an explicit MTP-off configuration")
        self.config = config
        self.embed = Embedding(vocab=config.padded_vocab, hidden=config.hidden)
        self.layers = nn.ModuleList(Block(config, layer_type) for layer_type in config.layer_types)
        self.norm = RMSNorm(hidden=config.hidden, eps=config.rms_eps, role="final")
        self.head = LMHead(vocab=config.vocab, hidden=config.hidden, padded_vocab=config.padded_vocab,
                           tied_to=self.embed.weight if config.tied_head else None)

    def pipeline_layers(self) -> nn.ModuleList:
        """Map native logical layer indices to the authored decoder modules."""
        return self.layers

    def forward(self, input_ids: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for layer in self.pipeline_layers():
            hidden = layer(hidden, seq)
        return self.head(self.norm(hidden))


__all__ = ["Block", "Model"]
