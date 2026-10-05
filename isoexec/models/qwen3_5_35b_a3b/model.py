"""Qwen3.5/3.6 decoder composed from ``isoexec.nn`` components. Construction registers meta tensors
and exposes the host embedding, decoder, final-norm, logits and log-probability stages.
"""

from __future__ import annotations

import torch
from torch import nn

from isoexec.nn import GDN, MLP, Attention, DecoderBlock, Embedding, LMHead, MoE, RMSNorm, Unexecuted
from isoexec.schema import SequenceContext, col, replicated
from isoexec.models.common.qwen3_5_config import FULL, GDN_OUT_NORM, LINEAR, NORM, ROUTING, Qwen35Config


def build_mixer(cfg: Qwen35Config, layer_type: str, *, device: torch.device | str) -> nn.Module:
    """The mixer of one row: a gated delta-net on a linear row, softmax GQA on a full row."""
    if layer_type == LINEAR:
        return GDN(
            hidden=cfg.hidden,
            key_heads=cfg.key_heads,
            value_heads=cfg.value_heads,
            key_head_dim=cfg.key_head_dim,
            value_head_dim=cfg.value_head_dim,
            conv_kernel=cfg.conv_kernel,
            out_norm=GDN_OUT_NORM,
            output_activation=cfg.gdn_out_gate,
            eps=cfg.rms_eps,
            device=device,
        )
    if layer_type == FULL:
        return Attention(
            hidden=cfg.hidden,
            heads=cfg.heads,
            kv_heads=cfg.kv_heads,
            head_dim=cfg.head_dim,
            rope_theta=cfg.rope_theta,
            rotary_fraction=cfg.partial_rotary,
            mrope_section=cfg.mrope_section,
            mrope_interleaved=cfg.mrope_interleaved,
            qk_norm=NORM,
            eps=cfg.rms_eps,
            out_gate=cfg.out_gate,
            device=device,
        )
    raise ValueError(f"{cfg.model_id}: unknown layer type {layer_type!r} (one of {[LINEAR, FULL]})")


def build_mlp(cfg: Qwen35Config, *, device: torch.device | str) -> nn.Module:
    """Build the checkpoint's dense MLP or mixture. Dense rows have no router or expert tensors."""
    if not cfg.is_moe:
        return MLP(hidden=cfg.hidden, intermediate=cfg.intermediate, device=device)
    return MoE(
        hidden=cfg.hidden,
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        intermediate=cfg.intermediate,
        routing=ROUTING,
        shared_intermediate=cfg.shared_intermediate,
        device=device,
    )


def build_block(cfg: Qwen35Config, layer_type: str, *, device: torch.device | str) -> DecoderBlock:
    """One row of the hybrid, mixer chosen by its type."""
    return DecoderBlock(
        mixer=build_mixer(cfg, layer_type, device=device),
        mlp=build_mlp(cfg, device=device),
        hidden=cfg.hidden,
        eps=cfg.rms_eps,
        convention=NORM,
        device=device,
    )


class _Decoder(nn.Module):
    """Register embedding, decoder rows, final norm and head in checkpoint order."""

    def __init__(self, cfg: Qwen35Config, *, device: torch.device | str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=cfg.padded_vocab, hidden=cfg.hidden, device=device)
        self.layers = nn.ModuleList(build_block(cfg, t, device=device) for t in cfg.layer_types)
        self.final_norm = RMSNorm(hidden=cfg.hidden, eps=cfg.rms_eps, convention=NORM, role="final", device=device)
        # A tie is one Parameter under two names, expressed by handing the object over rather than
        # by a flag; Qwen3.5-35B-A3B unties, and the head is its own [padded_vocab, hidden] tensor.
        self.head = LMHead(
            vocab=cfg.vocab,
            hidden=cfg.hidden,
            padded_vocab=cfg.padded_vocab,
            tied_to=self.embed.weight if cfg.tied_head else None,
            device=device,
        )


class _MtpRow(nn.Module):
    """``mtp.{d}``: the fused-eh glue and one decoder row, held and not executed."""

    def __init__(self, cfg: Qwen35Config, *, device: torch.device | str) -> None:
        super().__init__()
        h = cfg.hidden
        self.enorm = Unexecuted((h,), replicated(), device=device)
        self.hnorm = Unexecuted((h,), replicated(), device=device)
        self.proj = Unexecuted((h, 2 * h), col(), device=device)
        # The MTP row MIRRORS the last decoder row: mcore's clone-of-last convention, and HF ships
        # no MTP geometry to say otherwise.
        self.layers = build_block(cfg, cfg.layer_types[-1], device=device)
        self.final_norm = Unexecuted((h,), replicated(), device=device)

    def unexecuted_subtree(self) -> bool:
        """Mark the held MTP row as unexecuted. Its tensors remain loaded, sharded and
        synchronized, including rank-local expert pruning, while operation placement and
        inspection skip the subtree.
        """
        return True


class Model(nn.Module):
    """Composed decoder with host-facing embedding, hidden-state and output-head stages.
    Construction defaults to meta; placement and engine attachment happen separately.
    """

    def __init__(self, cfg: Qwen35Config, *, device: torch.device | str = "meta") -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = _Decoder(cfg, device=device)
        self.mtp = nn.ModuleList(_MtpRow(cfg, device=device) for _ in range(cfg.mtp_depth))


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
        mlp = (
            f"{cfg.num_experts} experts top-{cfg.top_k}"
            if cfg.is_moe
            else f"dense ffn={cfg.intermediate}"
        )
        return (
            f"{cfg.model_id}: {cfg.num_layers} rows "
            f"({sum(t == LINEAR for t in cfg.layer_types)} gdn / {sum(t == FULL for t in cfg.layer_types)} attn), "
            f"{mlp}, gate={cfg.out_gate!r}, mtp_depth={cfg.mtp_depth}"
        )


__all__ = ["Model", "build_block", "build_mixer", "build_mlp"]
