"""MiMo-7B decoder composed from ``isoexec.nn`` components. Construction registers meta tensors and
exposes the host embedding, decoder, final-norm, logits and log-probability stages.
"""

from __future__ import annotations

import torch
from torch import nn

from isoexec.nn import MLP, Attention, DecoderBlock, Embedding, LMHead, RMSNorm
from isoexec.schema import SequenceContext
from isoexec.models.mimo_7b.component_config import ACTIVATION, NORM, ROPE_STYLE, MiMoConfig


def build_mixer(cfg: MiMoConfig, *, device: torch.device | str) -> nn.Module:
    """Build biased-QKV grouped-query attention with full-width NeoX rotation, no q/k norm and no
    output gate.
    """
    return Attention(
        hidden=cfg.hidden,
        heads=cfg.heads,
        kv_heads=cfg.kv_heads,
        head_dim=cfg.head_dim,
        rope_theta=cfg.rope_theta,
        rotary_fraction=1.0,
        rope_style=ROPE_STYLE,
        qkv_bias=cfg.qkv_bias,
        qk_norm=None,
        eps=cfg.rms_eps,
        out_gate=None,
        device=device,
    )


def build_mlp(cfg: MiMoConfig, *, device: torch.device | str) -> nn.Module:
    """The MLP of one row: the dense gated MLP. ``isoexec.nn.MoE`` is what a mixture row would take."""
    return MLP(hidden=cfg.hidden, intermediate=cfg.intermediate, activation=ACTIVATION, device=device)


def build_block(cfg: MiMoConfig, *, device: torch.device | str) -> DecoderBlock:
    """One row: the two residual seams around the mixer and the MLP."""
    return DecoderBlock(
        mixer=build_mixer(cfg, device=device),
        mlp=build_mlp(cfg, device=device),
        hidden=cfg.hidden,
        eps=cfg.rms_eps,
        convention=NORM,
        device=device,
    )


class _Decoder(nn.Module):
    """Register embedding, decoder rows, final norm and head in checkpoint order."""

    def __init__(self, cfg: MiMoConfig, *, device: torch.device | str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=cfg.padded_vocab, hidden=cfg.hidden, device=device)
        self.layers = nn.ModuleList(build_block(cfg, device=device) for _ in range(cfg.num_layers))
        self.final_norm = RMSNorm(hidden=cfg.hidden, eps=cfg.rms_eps, convention=NORM, role="final", device=device)
        # A tie is one Parameter under two names, expressed by handing the object over rather than
        # by a flag; MiMo-7B-RL unties, and the head is its own [padded_vocab, hidden] tensor.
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

    def __init__(self, cfg: MiMoConfig, *, device: torch.device | str = "meta") -> None:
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
            f"{cfg.model_id}: {cfg.num_layers} dense rows "
            f"(attn {cfg.heads}q/{cfg.kv_heads}kv x {cfg.head_dim}, biased={cfg.qkv_bias}), "
            f"ffn={cfg.intermediate}, norm={NORM!r}, mtp_declared={cfg.declared_mtp_depth} (not held)"
        )


__all__ = ["Model", "build_block", "build_mixer", "build_mlp"]
