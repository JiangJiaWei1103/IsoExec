"""Gated delta-network mixer with explicit projections, convolution, and recurrent operations."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from isoexec.schema import GDN as GdnSpec
from isoexec.schema import ModelConfig, SequenceContext
from isoexec.tests.incumbent.bindings import TP_COPY, OpTable, UnboundOpError, identity, require
from .linear import packed_view, row_parallel_fn, split_columns
from .norms import check_convention
from isoexec.schema import gdn_vocabulary, torch_dtype


class GDN(nn.Module):
    """Parameters are the kind's logical sub-tensors (``q, k, v, z, beta, alpha, conv_w, A_log,
    dt_bias, out_norm, o``) under ``<ns>.mixer.``, allocated on ``device`` at full logical shape."""

    def __init__(self, cfg: ModelConfig, spec: GdnSpec, ns: str, table: OpTable, device: torch.device | str) -> None:
        super().__init__()
        self.spec, self.ns = spec, ns
        self.hk, self.hv = spec.num_key_heads, spec.num_value_heads
        self.dk, self.dv = spec.key_head_dim, spec.value_head_dim
        self.key_dim, self.value_dim = spec.key_dim, spec.value_dim
        self.chunk_size, self.eps = spec.chunk_size, cfg.rms_eps
        for t in gdn_vocabulary(ns, spec, cfg.hidden):
            role = t.name[len(ns) + len(".mixer.") :]
            self.register_parameter(role, nn.Parameter(torch.empty(t.shape, dtype=torch_dtype(t.dtype), device=device)))
        #: Use a verified packed projection alias, otherwise concatenate the live weights.
        self.packed_proj: Callable[[], torch.Tensor | None] | None = None
        self.bind(table)

    def bind(self, table: OpTable) -> None:
        """Resolve every op this module calls from ``table``. Resets ``core`` to the table's binding."""
        site = f"{self.ns}.mixer"
        self.ops = table
        self.mm = require(table, "mm", f"{site}.in_proj")
        self.row_parallel = row_parallel_fn(table)
        # The fused in_proj is COLUMN-parallel, so this rank's dx is a partial: identity forward,
        # fixed-tree SUM over the TP group in the backward. ``identity`` at TP=1 and on engines.
        self.tp_copy = table[TP_COPY].fn if TP_COPY in table else identity
        self.core = require(table, "gdn.core", f"{site}.core")
        owned = table["gdn.core"].owns
        self.conv = table["conv.short"].fn if "conv.short" in table else None
        if self.conv is None and "conv.short" not in owned:
            raise UnboundOpError(f"{site}.conv: op id 'conv.short' has no binding (bound: {table.op_ids()})")
        for stage, op in (("l2norm", "gdn.l2norm"), ("gating", "gdn.gating")):
            if op in table:
                raise ValueError(
                    f"{site}.{stage}: {op!r} is bound separately ({table[op].impl_id!r}); the GDN core "
                    f"normalizes and gates in-kernel, so the op must be owned by gdn.core"
                )
            if op not in owned:
                raise UnboundOpError(f"{site}.{stage}: op id {op!r} has no binding (bound: {table.op_ids()})")
        check_convention(table, "norms.gated_out", self.spec.out_norm)
        self.gated_norm = require(table, "norms.gated_out", f"{site}.out_norm")

    def forward(self, x: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        xc = self.tp_copy(x)
        T = xc.shape[0]  # the seam's output: the whole stream, also under sequence parallelism
        hk, hv, dk, dv = self.hk, self.hv, self.dk, self.dv
        kd, vd = self.key_dim, self.value_dim
        weights = (self.q, self.k, self.v, self.z, self.beta, self.alpha)
        w = self.packed_proj() if self.packed_proj is not None else None
        if w is None:  # no hook installed, or the alias could not be verified this forward
            w = packed_view(*weights)
        q, k, v, z, beta, alpha = split_columns(self.mm(xc, w), weights)
        if self.conv is not None:
            qkv = self.conv(torch.cat([q, k, v], dim=-1), self.conv_w, seq.cu_seqlens)
            q = qkv[:, :kd].reshape(T, hk, dk)
            k = qkv[:, kd : 2 * kd].reshape(T, hk, dk)
            v = qkv[:, 2 * kd : 2 * kd + vd].reshape(T, hv, dv)
        else:  # the core owns the conv: q/k/v stay the adjacent column views of the one GEMM
            q, k, v = q.reshape(T, hk, dk), k.reshape(T, hk, dk), v.reshape(T, hv, dv)
        o = self.core(q, k, v, alpha, beta, self.A_log, self.dt_bias, seq.cu_seqlens, self.chunk_size)
        y = self.gated_norm(o, z.reshape(T, hv, dv), self.out_norm, self.eps)
        return self.row_parallel(y, self.o)

    #: The name the packed in_proj operand is REGISTERED under (non-persistent buffer) when
    #: ops/mm/packed_proj packs this site.
    packed_proj_name = "in_proj_packed"

    def packed_proj_roles(self) -> tuple[str, ...]:
        """The in_proj members, in the order `packed_view` concatenates them."""
        return ("q", "k", "v", "z", "beta", "alpha")

    def describe(self) -> dict[str, str]:
        """``{op id: impl id}`` of the ops this module resolved; a subsumed conv reads
        ``subsumed<gdn.core>`` (report material)."""
        out = {
            "mm": self.ops["mm"].impl_id,
            "conv.short": self.ops["conv.short"].impl_id if self.conv is not None else "subsumed<gdn.core>",
            "gdn.core": self.ops["gdn.core"].impl_id,
            "norms.gated_out": self.ops["norms.gated_out"].impl_id,
        }
        if "collectives.row_parallel" in self.ops:
            out["collectives.row_parallel"] = self.ops["collectives.row_parallel"].impl_id
        if TP_COPY in self.ops:
            out[TP_COPY] = self.ops[TP_COPY].impl_id
        return out


__all__ = ["GDN"]
