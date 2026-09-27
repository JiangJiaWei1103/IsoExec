"""GLM-4.7-Flash: a 47-layer latent-attention decoder, written as a model.

One dense row, then forty-six mixture rows, every one of them an absorbed multi-head latent
attention mixer over a plain-gamma decoder block. That sentence is the whole architecture, and the
constructor below is that sentence in Python: ``first_k_dense`` is the checkpoint's own integer and
``if`` chooses the MLP.

What is NOT here is the point of the exercise. No layer table and no interpreter for one; no op
census; no cache inventory; no shard manifest; no host adapter; no ``OpTable`` threaded through the
constructor; no decoder row of its own, because norm-mixer-residual-norm-mlp-residual is every
decoder in the fleet and :class:`~isoexec.nn.DecoderBlock` is where the fleet keeps it. Each shared
component declares its own tensors (``tensor_axes``), its own engine-side state (``state_specs``)
and its own effective configuration (``facts``), and ``isoexec.nn.place`` -- the one tree walk a
host performs anyway -- reaches all three.

Construction is on ``device="meta"``: parameters are registered at GLOBAL shape, no op is resolved,
no kernel is imported and no device is touched. Everything that is a function of the placement, the
arch or the side happens later, in the one ``apply_placement`` walk the sharder owns.

The host-facing surface is four methods -- :meth:`Model.embed_input_ids`, :meth:`Model.forward`,
:meth:`Model.final_norm`, :meth:`Model.compute_logits` -- plus :meth:`Model.log_probs` for the
scoring check. They exist because a pipeline stage, a trainer and an engine each enter the model at
a different point; they are ordinary methods on an ordinary module, not an inherited protocol.

THE ONE COMPONENT THIS TIER DOES NOT SHIP
=========================================

The mixer is :class:`~isoexec.nn.LatentAttention`, and it is the only thing in this port that is not a
straight composition of ``isoexec.nn``: the tier ships ``Attention`` and ``GDN`` and no MLA. That
module's docstring says where it belongs (``isoexec/nn/mla.py``) and what the one line is that
proves it. Everything on this page treats it as what it is -- a mixer module handed to a
``DecoderBlock`` -- so relocating it changes one import here and one in ``weights.py``.

TWO MLP KINDS IN ONE DECODER
============================

GLM's first ``first_k_dense_replace`` rows run a dense SwiGLU and the rest run the mixture. That is
a per-row question and it is answered by ordinary Python over the checkpoint's integer -- which is
what the component tier buys: a block takes the modules it is handed, so a decoder with two MLP
kinds needs no switch anywhere in the tier and no second kind of row.

MTP
===

There is no ``mtp`` attribute on this model, deliberately. The released checkpoint ships 212
auxiliary tensors under ``model.layers.47.``; IsoExec's GLM contract excludes them at IMPORT
(``config.py``, ``weights.py::excluded_mtp_keys``) rather than holding them. That is MiMo's policy.
Qwen3.5's is the other one -- its MTP row is held, sharded and synced as
:class:`~isoexec.nn.Unexecuted` and executed by nothing -- and the component tier needed nothing new
for either: holding an unexecuted tensor is a class you instantiate, and not holding one is a class
you do not.
"""

from __future__ import annotations

import torch
from torch import nn

from ...nn import MLP, DecoderBlock, Embedding, LMHead, LatentAttention, MoE, RMSNorm
from ...schema import SequenceContext
from .component_config import ACTIVATION, NORM, ROUTING, SHARED_EXPERT_GATE, GLMConfig


def build_mixer(cfg: GLMConfig, *, device: torch.device | str) -> nn.Module:
    """The mixer of one row. Every GLM row is the same absorbed latent attention.

    ``rope_style`` is passed from the config rather than defaulted: the released checkpoint omits
    ``rope_interleave`` and its native default is ``true``, so the importer supplies the value and
    this constructor carries it. A row built at the component's own ``neox`` default would read the
    same bytes in a different lane order and generate incoherently (``config.py``).
    """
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
    """The MLP of row ``index``: dense below ``first_k_dense``, the mixture at and above it.

    The mixture's three non-obvious arguments are all this family's and all read from the
    checkpoint or pinned as family constants in ``config.py``: sigmoid scores with a
    bias-steered selection, a ``routed_scale`` the selected probabilities are multiplied by after
    they renormalize, and a shared expert with NO gate of its own.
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
    """``lm``: the embedding, the rows, the final norm and the head, in that order.

    The order is the checkpoint vocabulary's order and the inventory reads it straight off
    ``named_parameters()``, so the attribute names ARE the logical name segments and there is no
    second table saying so.
    """

    def __init__(self, cfg: GLMConfig, *, device: torch.device | str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=cfg.padded_vocab, hidden=cfg.hidden, device=device)
        self.layers = nn.ModuleList(build_block(cfg, i, device=device) for i in range(cfg.num_layers))
        self.final_norm = RMSNorm(hidden=cfg.hidden, eps=cfg.rms_eps, convention=NORM, role="final", device=device)
        # A tie is ONE Parameter under two names, expressed by handing the object over rather than
        # by a flag; GLM-4.7-Flash unties, and the head is its own [padded_vocab, hidden] tensor.
        self.head = LMHead(
            vocab=cfg.vocab,
            hidden=cfg.hidden,
            padded_vocab=cfg.padded_vocab,
            tied_to=self.embed.weight if cfg.tied_head else None,
            device=device,
        )


class Model(nn.Module):
    """GLM-4.7-Flash.

    Args:
        cfg: the validated family configuration (:mod:`.config`).
        device: ``"meta"`` by default -- construction registers parameters at GLOBAL shape, reads no
            checkpoint, resolves no op, imports no kernel and touches no device.
    """

    def __init__(self, cfg: GLMConfig, *, device: torch.device | str = "meta") -> None:
        super().__init__()
        self.cfg = cfg
        self.lm = _Decoder(cfg, device=device)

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
        that produce one -- here the mixture rows' full router scores, and not the dense row, which
        has no router. ``None`` means the caller wants none, which is an output-collection choice
        and never a numerics fork: a row computes the same tensors either way.

        The rope angle table is not built here. It is a pure function of the positions and the one
        rope schedule this model has, and the rows build it on first use through the sequence
        context, so a host that drives the layer loop itself gets the same one-per-forward table
        without this method being involved.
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
        return (
            f"{cfg.model_id}: {cfg.num_layers} rows "
            f"({cfg.first_k_dense} dense / {cfg.num_layers - cfg.first_k_dense} moe), "
            f"mla {cfg.heads}h q_lora={cfg.q_lora_rank} kv_lora={cfg.kv_lora_rank}, "
            f"{cfg.num_experts} experts top-{cfg.top_k} scale={cfg.routed_scale}, "
            f"norm={NORM!r}, mtp_declared={cfg.declared_mtp_depth} (not held)"
        )


__all__ = ["Model", "build_block", "build_mixer", "build_mlp"]
