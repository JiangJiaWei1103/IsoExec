"""Softmax grouped-query attention with explicit projection, cache, and output operations."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from ..schema import Attn, ModelConfig, SequenceContext
from .bindings import TP_COPY, OpTable, identity, require
from .linear import row_parallel_fn, split_columns
from .norms import check_convention
from .rope import ensure_rope_freqs, resolve_rope
from .vocabulary import attention_vocabulary, torch_dtype


class Attention(nn.Module):
    """Parameters are the kind's logical sub-tensors (``q, k, v, [gate], [q_norm, k_norm], o``) under
    ``<ns>.mixer.``, allocated on ``device`` at full logical shape."""

    def __init__(self, cfg: ModelConfig, spec: Attn, ns: str, table: OpTable, device: torch.device | str) -> None:
        super().__init__()
        self.spec, self.ns = spec, ns
        self.num_q_heads, self.num_kv_heads = spec.num_q_heads, spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.scale, self.eps = 1.0 / math.sqrt(spec.head_dim), cfg.rms_eps
        for t in attention_vocabulary(ns, spec, cfg.hidden):
            role = t.name[len(ns) + len(".mixer.") :]
            self.register_parameter(role, nn.Parameter(torch.empty(t.shape, dtype=torch_dtype(t.dtype), device=device)))
        if spec.out_gate is None:
            self.gate = None
        self.rotary = resolve_rope(spec)
        self.kv_gather = identity  # geometry-bearing: ``shard_meta`` assigns it, never ``bind()``
        self.tp_copy = identity
        #: The free-alias hook for the fused q|k|v|gate operand. ``None`` until a build path calls
        #: ``ops/mm/packed_proj.attach``; ``None`` from the hook means "four separate GEMMs".
        self.packed_proj: Callable[[], torch.Tensor | None] | None = None
        self.bind(table)

    def bind(self, table: OpTable) -> None:
        """Resolve every op this module calls from ``table`` (construction, and again after ``shard()``
        installs the placement's collectives). Resets ``core`` to the table's binding."""
        site = f"{self.ns}.mixer"
        self.ops = table
        self.mm = require(table, "mm", f"{site}.qkv_proj")
        self.row_parallel = row_parallel_fn(table)
        self.tp_copy = table[TP_COPY].fn if TP_COPY in table else identity
        if self.spec.qk_norm is not None:
            check_convention(table, "norms.qk", self.spec.qk_norm)
            self.qk_norm = require(table, "norms.qk", f"{site}.qk_norm")
        # A ``norms.qk`` binding that SUBSUMES ``rope.apply`` is the fused q/k-norm + rope kernel
        # (ops/rope/rope_sm90, selected by arch): forward calls it once, and there is no rope entry.
        fused = self.spec.qk_norm is not None and "rope.apply" in table["norms.qk"].subsumes
        self.rope = None if fused else require(table, "rope.apply", f"{site}.positional")
        self.core = require(table, "attention.core.gqa", f"{site}.core")
        if self.gate is not None:
            self.attn_gate = require(table, "attention.gate", f"{site}.out_gate")

    def forward(self, x: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        hq, hk, d = self.num_q_heads, self.num_kv_heads, self.head_dim
        xc = self.tp_copy(x)
        # The token count the mixer works on is the seam's OUTPUT: under sequence parallelism the
        # input is this rank's chunk and ``tp_copy`` is the sequence all-gather.
        T = xc.shape[0]
        w = self.packed_proj() if self.packed_proj is not None else None
        if w is None:  # no hook installed, a kv_gather seam, or the alias could not be verified
            q = self.mm(xc, self.q).view(T, hq, d)
            k = self.kv_gather(self.mm(xc, self.k)).view(T, hk, d)
            v = self.kv_gather(self.mm(xc, self.v)).view(T, hk, d)
            gate = self.mm(xc, self.gate).view(T, hq, d) if self.gate is not None else None
        else:  # ONE GEMM; q/k/v/gate are adjacent COLUMN VIEWS of its output, never copies
            members = self.packed_proj_members()
            parts = split_columns(self.mm(xc, w), members)
            q, k, v = parts[0].view(T, hq, d), parts[1].view(T, hk, d), parts[2].view(T, hk, d)
            gate = parts[3].view(T, hq, d) if self.gate is not None else None
        if self.spec.qkv_bias:
            q = q + self.q_bias.view(hq, d)
            k = k + self.kv_gather(self.k_bias.view(1, -1)).view(hk, d)
            v = v + self.kv_gather(self.v_bias.view(1, -1)).view(hk, d)
        if self.rope is None:  # fused q/k norm + rope (norms.qk subsumes rope.apply)
            q, k = self.qk_norm(q, k, self.q_norm, self.k_norm, self.eps, seq=seq, rotary=self.rotary, spec=self.spec)
        else:
            if self.spec.qk_norm is not None:
                q = self.qk_norm(q, self.q_norm, self.eps)
                k = self.qk_norm(k, self.k_norm, self.eps)
            # computed ONCE per forward, carried on seq; a positions-only binding does not read it
            angles = None if getattr(self.rope, "positions_only", False) else ensure_rope_freqs(seq, self.rotary)
            q, k = self.rope(q, k, angles, style=self.rotary.style, rotary_dim=self.rotary.rotary_dim, seq=seq)
        o = self.core(q, k, v, seq.cu_seqlens, seq.max_q, self.scale)
        if gate is not None:
            o = self.attn_gate(o, gate)
        return self.row_parallel(o.reshape(T, -1), self.o)

    #: The name the packed q|k|v|gate operand is REGISTERED under (non-persistent buffer).
    packed_proj_name = "qkv_packed"

    def packed_proj_members(self) -> tuple[torch.Tensor, ...]:
        """The projection parameters the fused GEMM concatenates, in column order."""
        return (self.q, self.k, self.v) if self.gate is None else (self.q, self.k, self.v, self.gate)

    def packed_proj_roles(self) -> tuple[str, ...]:
        """Return projection roles eligible for packing; exclude projections requiring KV gathering."""
        if self.kv_gather is not identity:
            return ()
        return ("q", "k", "v") if self.gate is None else ("q", "k", "v", "gate")

    def describe(self) -> dict[str, str]:
        """``{op id: impl id}`` of the ops this module resolved (report material)."""
        ops = ["mm", "attention.core.gqa"] + (["rope.apply"] if self.rope is not None else [])
        if self.spec.qk_norm is not None:
            ops.append("norms.qk")
        if self.gate is not None:
            ops.append("attention.gate")
        if "collectives.row_parallel" in self.ops:
            ops.append("collectives.row_parallel")
        if TP_COPY in self.ops:
            ops.append(TP_COPY)
        return {op: self.ops[op].impl_id for op in ops}


__all__ = ["Attention"]
