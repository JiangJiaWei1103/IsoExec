"""Qwen1.5-MoE decoder with explicit per-layer router outputs."""

import torch
from torch import nn

from isoexec.nn import Attention, Embedding, LMHead, MoE, RMSNorm
from isoexec.schema import SequenceContext

from .config import Config


class Block(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(hidden=config.hidden_size, eps=config.rms_norm_eps, convention="rms")
        self.attn = Attention(hidden=config.hidden_size, heads=config.num_attention_heads,
            kv_heads=config.num_key_value_heads, head_dim=config.hidden_size // config.num_attention_heads,
            rope_theta=config.rope_theta, qkv_bias=True, qk_norm=None, out_gate=None)
        self.mlp_norm = RMSNorm(hidden=config.hidden_size, eps=config.rms_norm_eps,
                                convention="rms", role="pre_mlp")
        self.mlp = MoE(hidden=config.hidden_size, num_experts=config.num_experts,
            top_k=config.num_experts_per_tok, intermediate=config.moe_intermediate_size,
            shared_intermediate=config.shared_expert_intermediate_size,
            routing="softmax", weight_after_fc2=True)

    def forward(self, hidden: torch.Tensor, seq: SequenceContext) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = hidden + self.attn(self.attn_norm(hidden), seq)
        value, scores = self.mlp(self.mlp_norm(hidden), seq, return_aux=True)
        return hidden + value, scores


class Model(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.embed = Embedding(vocab=config.vocab_size, hidden=config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(hidden=config.hidden_size, eps=config.rms_norm_eps, convention="rms", role="final")
        self.head = LMHead(vocab=config.vocab_size, hidden=config.hidden_size)

    def pipeline_layers(self) -> nn.ModuleList:
        return self.layers

    def forward(self, input_ids: torch.Tensor, seq: SequenceContext) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden = self.embed(input_ids)
        aux = {}
        for index, layer in enumerate(self.layers):
            hidden, scores = layer(hidden, seq)
            aux[f"layers.{index}.mlp.router.scores_full"] = scores
        return self.head(self.norm(hidden)), aux
