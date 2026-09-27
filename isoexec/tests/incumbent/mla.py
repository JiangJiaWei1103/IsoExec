"""Low-rank MLA projections with a host-bound absorbed attention core."""

import torch
from torch import nn

from isoexec.schema import MLA, ModelConfig, SequenceContext
from isoexec.tests.incumbent.bindings import TP_COPY, identity, require
from .linear import row_parallel_fn
from .rope import RotaryTables, ensure_rope_freqs, rotary_freqs
from isoexec.schema import mla_vocabulary, torch_dtype


class LatentAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, spec: MLA, ns, table, device):
        super().__init__()
        self.spec, self.ns, self.eps = spec, ns, cfg.rms_eps
        self.num_q_heads = spec.num_q_heads
        self.scale = spec.head_dim ** -.5
        for tensor in mla_vocabulary(ns, spec, cfg.hidden):
            role = tensor.name.split(".mixer.", 1)[1]
            self.register_parameter(role, nn.Parameter(torch.empty(tensor.shape, dtype=torch_dtype(tensor.dtype), device=device)))
        self.rotary = RotaryTables(spec.rotary_dim, spec.rope_style, spec.rope_theta,
            lambda positions: rotary_freqs(positions, spec.rope_theta, spec.rotary_dim))
        self.bind(table)

    def bind(self, table):
        self.ops = table
        self.mm = require(table, "mm", f"{self.ns}.mixer.projections")
        self.norm = require(table, "norms.mla", f"{self.ns}.mixer.latent_norm")
        self.rope = require(table, "rope.apply", f"{self.ns}.mixer.positional")
        self.core = require(table, "attention.core.mla", f"{self.ns}.mixer.core")
        self.row_parallel = row_parallel_fn(table)
        self.tp_copy = table[TP_COPY].fn if TP_COPY in table else identity

    def forward(self, x, seq: SequenceContext):
        s, t, heads = self.spec, x.shape[0], self.num_q_heads
        # Down projections and their norms are replicated. The TP autograd wire
        # belongs AFTER them, where q_up/kv_up branch into head shards.
        q_latent = self.norm(self.mm(x, self.q_down), self.q_norm, self.eps)
        q = self.mm(self.tp_copy(q_latent), self.q_up).view(t, heads, s.head_dim)
        q_nope, q_pe = q.split((s.qk_nope_head_dim, s.qk_rope_head_dim), dim=-1)
        kv = self.mm(x, self.kv_down)
        c, k_pe = kv.split((s.kv_lora_rank, s.qk_rope_head_dim), dim=-1)
        c = self.tp_copy(self.norm(c, self.kv_norm, self.eps))
        k_pe = self.tp_copy(k_pe).unsqueeze(1)
        if getattr(self.rope, "accepts_interleaved_pairs", False):
            # The selected rope provider: reads the raw lanes and writes the same rotate-half
            # order the gather below produces, without the gather copies or the angle table.
            q_pe, k_pe = self.rope(q_pe, k_pe, None, style="neox", rotary_dim=s.rotary_dim, seq=seq,
                                   input_pairs=s.rope_style)
        else:
            angles = ensure_rope_freqs(seq, self.rotary)
            if s.rope_style == "interleaved":
                # MLA checkpoints store rotary lanes as adjacent (real, imaginary)
                # pairs. HF's MLA interleave operation first gathers the even and
                # odd lanes into rotate-half coordinates, then applies NeoX RoPE.
                # Keep that exact coordinate order in both queries and cached keys.
                q_pe = q_pe.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
                k_pe = k_pe.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
            q_pe, k_pe = self.rope(q_pe, k_pe, angles, style="neox", rotary_dim=s.rotary_dim, seq=seq)
        weight = self.kv_up.view(heads, s.qk_nope_head_dim + s.v_head_dim, s.kv_lora_rank)
        out = self.core(q_nope, q_pe, c, k_pe.squeeze(1), weight[:, :s.qk_nope_head_dim],
                        weight[:, s.qk_nope_head_dim:], seq, self.scale)
        return self.row_parallel(out.reshape(t, heads * s.v_head_dim), self.o)

    def describe(self):
        return {key: self.ops[key].impl_id for key in ("mm", "norms.mla", "rope.apply", "attention.core.mla")}
