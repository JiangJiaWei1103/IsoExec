"""GLM-4.7-Flash decoder composed from ``isoexec.nn`` components. Construction registers meta
tensors and exposes the host embedding, decoder, final-norm, logits and log-probability stages.
"""

from __future__ import annotations

import torch
from torch import nn

from isoexec.nn import MLP, DecoderBlock, Embedding, LMHead, LatentAttention, MoE, RMSNorm
from isoexec.schema import SequenceContext
from isoexec.models.glm4_7_flash.component_config import ACTIVATION, NORM, ROUTING, SHARED_EXPERT_GATE, GLMConfig


def build_mixer(cfg: GLMConfig, *, device: torch.device | str) -> nn.Module:
    """Build the absorbed MLA row with explicit plain-gamma and checkpoint rotary-lane conventions."""
    return LatentAttention(
        hidden=cfg.hidden,
        heads=cfg.heads,
        q_lora_rank=cfg.q_lora_rank,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim,
        rope_theta=cfg.rope_theta,
        rope_style=cfg.rope_style,
        norm_convention=NORM,
        eps=cfg.rms_eps,
        device=device,
    )


def build_mlp(cfg: GLMConfig, index: int, *, device: torch.device | str) -> nn.Module:
    """Build a dense MLP before ``first_k_dense`` and a mixture afterward. Mixture rows use
    selection-only correction bias and an ungated shared expert.
    """
    if not cfg.is_moe_row(index):
        return MLP(hidden=cfg.hidden, intermediate=cfg.dense_intermediate, activation=ACTIVATION, device=device)
    return MoE(
        hidden=cfg.hidden,
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        intermediate=cfg.expert_intermediate,
        routing=ROUTING,
        shared_intermediate=cfg.shared_intermediate,
        shared_expert_gate=SHARED_EXPERT_GATE,
        routed_scale=cfg.routed_scale,
        device=device,
    )


def build_block(cfg: GLMConfig, index: int, *, device: torch.device | str) -> DecoderBlock:
    """One row: the two residual seams around the latent mixer and this row's MLP."""
    return DecoderBlock(
        mixer=build_mixer(cfg, device=device),
        mlp=build_mlp(cfg, index, device=device),
        hidden=cfg.hidden,
        eps=cfg.rms_eps,
        convention=NORM,
        device=device,
    )


class _Decoder(nn.Module):
    """Register embedding, decoder rows, final norm and head in checkpoint order."""

    def __init__(self, cfg: GLMConfig, *, device: torch.device | str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=cfg.padded_vocab, hidden=cfg.hidden, device=device)
        self.layers = nn.ModuleList(build_block(cfg, i, device=device) for i in range(cfg.num_layers))
        self.final_norm = RMSNorm(hidden=cfg.hidden, eps=cfg.rms_eps, convention=NORM, role="final", device=device)
        # A tie is one Parameter under two names, expressed by handing the object over rather than
        # by a flag; GLM-4.7-Flash unties, and the head is its own [padded_vocab, hidden] tensor.
        self.head = LMHead(
            vocab=cfg.vocab,
            hidden=cfg.hidden,
            padded_vocab=cfg.padded_vocab,
            tied_to=self.embed.weight if cfg.tied_head else None,
            device=device,
        )


class Model(nn.Module):
    """Composed decoder with host-facing embedding, hidden-state and output-head stages.
    Construction defaults to meta; placement and engine attachment happen separately.
    """

    def __init__(self, cfg: GLMConfig, *, device: torch.device | str = "meta") -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = _Decoder(cfg, device=device)


    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids to the residual stream. Vocabulary-parallel at TP>1; the seam is the embedding's."""
        return self.lm.embed(input_ids)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        seq: SequenceContext,
        aux: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run every decoder row in order, then the final norm. ``aux`` collects mixture router
        scores in place without changing numerical behavior. Rows cache rotary angles in the
        sequence context on first use.
        """
        h = inputs_embeds
        for block in self.lm.layers:
            h = block(h, seq, aux)
        return self.final_norm(h)

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        """Apply the final decoder norm as a separate pipeline-host entry point."""
        return self.lm.final_norm(h)

    def compute_logits(self, hidden: torch.Tensor, *, replicated_tokens: bool = False) -> torch.Tensor:
        """fp32 logits for the rows the host's ``lm_head_slice`` selects, padding columns trimmed."""
        return self.lm.head(hidden, replicated_tokens=replicated_tokens)

    def log_probs(self, logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0):
        """Log-softmax over ``logits / T``, before any restriction the sampler applies."""
        return self.lm.head.log_probs(logits_fp32, targets, temperature)

    def extra_repr(self) -> str:
        cfg = self.cfg
        return (
            f"{cfg.model_id}: {cfg.num_layers} rows "
            f"({cfg.first_k_dense} dense / {cfg.num_layers - cfg.first_k_dense} moe), "
            f"mla {cfg.heads}h q_lora={cfg.q_lora_rank} kv_lora={cfg.kv_lora_rank}, "
            f"{cfg.num_experts} experts top-{cfg.top_k} scale={cfg.routed_scale}, "
            f"norm={NORM!r}, mtp_declared={cfg.declared_mtp_depth} (not held)"
        )


__all__ = ["Model", "build_block", "build_mixer", "build_mlp"]
