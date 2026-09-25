"""The Qwen3.5/3.6 hybrid decoder, written as a model.

Three linear (gated delta-net) rows then one softmax-attention row, as many times over as the
checkpoint has rows, every row's MLP the same SwiGLU -- a 256-expert top-8 mixture with one
always-on shared expert on the 35B-A3B, a dense fc1/fc2 pair on the 9B and the 27B -- and one MTP
row's parameters held beside the decoder. That sentence is the whole architecture, and the
constructor below is that sentence in Python: ``layer_types`` is the checkpoint's own field, ``if``
chooses the mixer, and ``cfg.is_moe`` chooses between :class:`~isoexec.nn.MoE` and
:class:`~isoexec.nn.MLP`.

ONE MODEL FOR THE FAMILY
========================

The mixture and the dense members of this family differ in the MLP and in nothing else, so they are
one ``Model`` over one config and not three folders holding three copies of the same forward. What
would have been copied is the part that must not drift: the hybrid's row pattern, the gated-GQA
row, the GDN row's eight tensors, the MTP policy and the whole host-facing surface. ``build_mlp``
below is the entire difference, and it is four lines. ``models/qwen3_5_9b_experimental`` and
``models/qwen3_6_27b_experimental`` are this module's Tier-0 clients: a checkpoint's ``config.json``
and an entry point, no forward code of their own.

What is NOT here is the point of the exercise. No layer table and no interpreter for one; no op
census; no cache inventory; no shard manifest; no host adapter; no ``OpTable`` threaded through the
constructor; no decoder row of its own, because norm-mixer-residual-norm-mlp-residual is every
decoder in the fleet and :class:`~isoexec.nn.DecoderBlock` is where the fleet keeps it. Each shared
component declares its own tensors (``tensor_axes``), its own engine-side state (``state_specs``)
and its own effective configuration (``facts``), and ``isoexec.nn.place`` -- the one tree walk a
host performs anyway -- reaches all three. A reader who wants to know what this model computes reads
``forward``; a reader who wants to know how the convolution is sharded reads
``isoexec/nn/gdn.py``, which is where that fact belongs.

Construction is on ``device="meta"``: parameters are registered at GLOBAL shape, no op is resolved,
no kernel is imported and no device is touched. Everything that is a function of the placement, the
arch or the side happens later, in the one ``apply_placement`` walk the sharder owns.

The host-facing surface is four methods -- :meth:`Model.embed_input_ids`, :meth:`Model.forward`,
:meth:`Model.final_norm`, :meth:`Model.compute_logits` -- plus :meth:`Model.log_probs` for the
scoring check. They exist because a pipeline stage, a trainer and an engine each enter the model at
a different point; they are ordinary methods on an ordinary module, not an inherited protocol.

MTP
===

Qwen3.5 ships one MTP row and IsoExec's policy for this family is unchanged: its parameters are
loadable, checkpointed and synced, and nothing executes them. So the row is built from the same
components a decoder row is built from (it mirrors the last decoder row, mcore's clone-of-last
convention), and its four glue tensors are :class:`~isoexec.nn.Unexecuted`: loaded, sharded and
synced, and computed with by nothing on either host.
"""

from __future__ import annotations

import torch
from torch import nn

from ...nn import GDN, MLP, Attention, DecoderBlock, Embedding, LMHead, MoE, RMSNorm, Unexecuted
from ...schema import SequenceContext, col, replicated
from .config import FULL, GDN_OUT_NORM, LINEAR, NORM, ROUTING, Qwen35Config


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
    """The MLP of one row: the mixture on a MoE checkpoint, the dense SwiGLU on a dense one.

    EVERY row of a given checkpoint gets the same kind -- ``decoder_sparse_step`` and
    ``mlp_only_layers`` are pinned at import so no row of a mixture checkpoint is dense -- so the
    question is asked of the config once per row and never of the row index. This function is the
    whole difference between the 35B-A3B and the 9B/27B compositions; see the module docstring.
    """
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
    """``lm``: the embedding, the rows, the final norm and the head, in that order.

    The order is the checkpoint vocabulary's order and the inventory reads it straight off
    ``named_parameters()``, so the attribute names ARE the logical name segments and there is no
    second table saying so.
    """

    def __init__(self, cfg: Qwen35Config, *, device: torch.device | str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=cfg.padded_vocab, hidden=cfg.hidden, device=device)
        self.layers = nn.ModuleList(build_block(cfg, t, device=device) for t in cfg.layer_types)
        self.final_norm = RMSNorm(hidden=cfg.hidden, eps=cfg.rms_eps, convention=NORM, role="final", device=device)
        # A tie is ONE Parameter under two names, expressed by handing the object over rather than
        # by a flag; Qwen3.5-35B-A3B unties, and the head is its own [padded_vocab, hidden] tensor.
        self.head = LMHead(
            vocab=cfg.vocab,
            hidden=cfg.hidden,
            padded_vocab=cfg.padded_vocab,
            tied_to=self.embed.weight if cfg.tied_head else None,
            device=device,
        )


class _MtpRow(nn.Module):
    """``mtp.{d}``: the fused-eh glue and one decoder row, held and not executed (see the module docstring)."""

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
        """True: this row's glue AND its mirrored decoder row are held, and neither host runs them.

        Three of the five children say it for themselves -- they are :class:`~isoexec.nn.Unexecuted`
        -- and ``layers`` cannot, because it is built from the same components a row that RUNS is
        built from and looks exactly like one. Saying it at the root is what makes the two halves
        one statement, and it is the statement the policy in the module docstring already makes in
        prose: Qwen3.5's MTP parameters are loadable, checkpointed and synced, and nothing executes
        them.

        What it buys is a peer comparison that is about arithmetic. A trainer would otherwise place
        and resolve ``mtp.0.layers.mixer``, while an engine adapter binds ``lm.layers`` and nothing
        else -- so the same site would report a resolved core on one peer and an ``attach_core``
        still waiting on the other, a difference in the record at a site that computes nothing on
        either. ``inventory`` ignores this method, so every tensor under here keeps its logical
        name, its shard rule and its place in the weight sync.
        """
        return True


class Model(nn.Module):
    """Qwen3.5-35B-A3B.

    Args:
        cfg: the validated family configuration (:mod:`.config`).
        device: ``"meta"`` by default -- construction registers parameters at GLOBAL shape, reads no
            checkpoint, resolves no op, imports no kernel and touches no device.
    """

    def __init__(self, cfg: Qwen35Config, *, device: torch.device | str = "meta") -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = _Decoder(cfg, device=device)
        self.mtp = nn.ModuleList(_MtpRow(cfg, device=device) for _ in range(cfg.mtp_depth))

    # -- the host-facing surface -------------------------------------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids to the residual stream. Vocabulary-parallel at TP>1; the seam is the embedding's."""
        return self.lm.embed(input_ids)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        seq: SequenceContext,
        aux: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The decoder: every row in order, then the final norm.

        ``aux`` is the trainer's side-output dict, threaded through and written IN PLACE by the rows
        that produce one (the mixture's full router scores). ``None`` means the caller wants none,
        which is an output-collection choice and never a numerics fork: a row computes the same
        tensors either way.

        The rope angle table is not built here. It is a pure function of the positions and the one
        rope schedule this model has, and the attention rows build it on first use through the
        sequence context, so a host that drives the layer loop itself gets the same one-per-forward
        table without this method being involved.
        """
        h = inputs_embeds
        for block in self.lm.layers:
            h = block(h, seq, aux)
        return self.final_norm(h)

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        """The final-norm stage alone: a pipeline host that iterates ``lm.layers`` itself applies it
        on the last stage only, and :meth:`forward` composes exactly this."""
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
