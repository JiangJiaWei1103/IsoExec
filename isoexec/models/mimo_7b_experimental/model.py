"""MiMo-7B-RL: a 36-layer dense decoder, written as a model.

Thirty-six identical rows -- biased-QKV softmax grouped-query attention, then a dense SwiGLU MLP --
an untied head, and nothing else. That sentence is the whole architecture, and the constructor below
is that sentence in Python: a ``range`` over ``num_layers``, one mixer kind, one MLP kind.

What is NOT here is the point of the exercise. No layer table and no interpreter for one; no op
census; no cache inventory; no shard manifest; no host adapter; no ``OpTable`` threaded through the
constructor; no decoder row of its own, because norm-mixer-residual-norm-mlp-residual is every
decoder in the fleet and :class:`~isoexec.nn.DecoderBlock` is where the fleet keeps it. Each shared
component declares its own tensors (``tensor_axes``), its own engine-side state (``state_specs``)
and its own effective configuration (``facts``), and ``isoexec.nn.place`` -- the one tree walk a host
performs anyway -- reaches all three.

Construction is on ``device="meta"``: parameters are registered at GLOBAL shape, no op is resolved,
no kernel is imported and no device is touched. Everything that is a function of the placement, the
arch or the side happens later, in the one ``apply_placement`` walk the sharder owns.

The host-facing surface is four methods -- :meth:`Model.embed_input_ids`, :meth:`Model.forward`,
:meth:`Model.final_norm`, :meth:`Model.compute_logits` -- plus :meth:`Model.log_probs` for the
scoring check. They exist because a pipeline stage, a trainer and an engine each enter the model at
a different point; they are ordinary methods on an ordinary module, not an inherited protocol.

What this row does NOT have
===========================

The absences are the port's content, because every one of them is a constructor argument on a
shared component rather than a branch anywhere:

* no q/k norm (``qk_norm=None``), so the softmax row's positional stage is the rotation alone and
  the ``norms.qk`` slot is declared unbound with the reason "this row has no q/k norm";
* no output gate (``out_gate=None``), so there is no ``gate`` projection and no fourth column in the
  packed q|k|v operand;
* a BIAS on q, k and v (``qkv_bias=True``), which no Qwen3.5 row has. The bias is added after the
  projection is viewed as heads, and under a below-unit kv split it rides the same ``kv_gather``
  seam the k/v activations do -- a fact ``isoexec.nn.Attention`` already owned and this folder
  inherited without writing a line of it;
* full NeoX rope, no partial factor, no MRoPE;
* a DENSE MLP: two fc1 GEMMs and a row-parallel fc2, no router, no experts, no shared expert, and
  therefore no ``aux`` entry from any row of this model.

MTP
===

There is no ``mtp`` attribute on this model, deliberately, and that is where MiMo's policy parts
from Qwen3.5's. The released checkpoint ships sixteen MTP tensors; IsoExec's MiMo contract excludes
them at IMPORT (``config.py``, ``weights.py::EXCLUDED_MTP_KEYS``) rather than holding them. Qwen3.5
holds its MTP row -- loaded, sharded, synced, executed by nothing -- as
:class:`~isoexec.nn.Unexecuted` plus a subtree that answers ``unexecuted_subtree()``.

Both policies are expressible, and the component tier needed nothing new for either: holding an
unexecuted tensor is a class you instantiate, and not holding one is a class you do not. The cost of
the difference lands entirely in ``weights.py``, where an EXCLUDED tensor needs a closed allowlist of
the keys the loader will drop, while a HELD one needs a rename row like any other.
"""

from __future__ import annotations

import torch
from torch import nn

from ...nn import MLP, Attention, DecoderBlock, Embedding, LMHead, RMSNorm
from ...schema import SequenceContext
from .config import ACTIVATION, NORM, ROPE_STYLE, MiMoConfig


def build_mixer(cfg: MiMoConfig, *, device: torch.device | str) -> nn.Module:
    """The mixer of one row. Every MiMo row is the same biased, ungated, un-normed softmax GQA.

    ``qk_norm=None`` and ``out_gate=None`` are passed rather than left to default: the component's
    defaults are the Qwen3.5 shape, and a row that inherited them would register two gammas and a
    gate projection this checkpoint does not have -- which PROOF 1 would catch, but only after the
    model had silently claimed three tensors that do not exist.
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
    """``lm``: the embedding, the rows, the final norm and the head, in that order.

    The order is the checkpoint vocabulary's order and the inventory reads it straight off
    ``named_parameters()``, so the attribute names ARE the logical name segments and there is no
    second table saying so.
    """

    def __init__(self, cfg: MiMoConfig, *, device: torch.device | str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=cfg.padded_vocab, hidden=cfg.hidden, device=device)
        self.layers = nn.ModuleList(build_block(cfg, device=device) for _ in range(cfg.num_layers))
        self.final_norm = RMSNorm(hidden=cfg.hidden, eps=cfg.rms_eps, convention=NORM, role="final", device=device)
        # A tie is ONE Parameter under two names, expressed by handing the object over rather than
        # by a flag; MiMo-7B-RL unties, and the head is its own [padded_vocab, hidden] tensor.
        self.head = LMHead(
            vocab=cfg.vocab,
            hidden=cfg.hidden,
            padded_vocab=cfg.padded_vocab,
            tied_to=self.embed.weight if cfg.tied_head else None,
            device=device,
        )


class Model(nn.Module):
    """MiMo-7B-RL.

    Args:
        cfg: the validated family configuration (:mod:`.config`).
        device: ``"meta"`` by default -- construction registers parameters at GLOBAL shape, reads no
            checkpoint, resolves no op, imports no kernel and touches no device.
    """

    def __init__(self, cfg: MiMoConfig, *, device: torch.device | str = "meta") -> None:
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
        that produce one. No MiMo row produces one -- a dense MLP has no router scores to report --
        so this model writes nothing into it, and that absence is asserted rather than assumed
        (``tests/test_forward_parity_cpu.py``). ``None`` means the caller wants none, which is an
        output-collection choice and never a numerics fork.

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
        return (
            f"{cfg.model_id}: {cfg.num_layers} dense rows "
            f"(attn {cfg.heads}q/{cfg.kv_heads}kv x {cfg.head_dim}, biased={cfg.qkv_bias}), "
            f"ffn={cfg.intermediate}, norm={NORM!r}, mtp_declared={cfg.declared_mtp_depth} (not held)"
        )


__all__ = ["Model", "build_block", "build_mixer", "build_mlp"]
