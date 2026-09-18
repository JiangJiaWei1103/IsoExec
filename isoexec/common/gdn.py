"""``GDN``: the gated-delta-net mixer as one module with a written-out forward (design 00 section 2.2).

For ``x [T, H]`` and a ``SequenceContext`` it computes::

    q, k, v, z, beta, alpha = split_columns(mm(x, cat(q_w, k_w, v_w, z_w, beta_w, alpha_w)))  # ONE GEMM,
                                                                                            # six column views
    q, k, v = split(conv(cat(q, k, v), conv_w, cu_seqlens))    # ``conv.short`` bound (trainer / reference)
    q, k, v = q.reshape(T, hk, dk), k.reshape(T, hk, dk), v.reshape(T, hv, dv)   # views either way
    o       = core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size)   # [T, hv, dv]
    y       = gated_norm(o, z.reshape(T, hv, dv), out_norm, eps)                   # [T, hv * dv]
    out     = row_parallel(y, o_w)

Ops: ``mm``, ``conv.short``, ``gdn.core`` (which owns ``gdn.l2norm`` and ``gdn.gating``: every
shipped core normalizes and gates in-kernel, and a table that binds either separately is refused),
``norms.gated_out`` and ``collectives.row_parallel`` (``mm`` when unbound). An engine table binds no
``conv.short``: its ``gdn.core`` subsumes it, and the core receives q/k/v PRE-conv as the adjacent
column views of the one in_proj GEMM, which is the layout its state machine consumes without a copy.
``core`` is a plain attribute: an engine host replaces it with its cpr state-pool twin after
``shard()``. Head counts and ``key_dim`` / ``value_dim`` are read at call time -- ``shard()``
rewrites them after construction.

The one-GEMM in_proj is bit-neutral by the ``mm`` region's own contract, not by argument: the
batch-invariant kernel's K-reduction is fixed by ``BLOCK_SIZE_K`` and no split-K, so an output
element does not depend on which columns share its launch (``ops/mm/mm_tiles.py`` certifies exactly
this), and every cuBLASLt shape the census admits is admitted only after a bit compare against that
kernel (``ops/mm/mm_cublaslt.py``). Six GEMMs or one, each column is the same function of ``x`` and
its weight row. What changes is launches: one instead of six per GDN layer, two of which -- ``beta``
and ``alpha`` at N = hv / TP -- had no census shape and ran the 128-wide-tile Triton kernel with
124 of 128 columns masked.

The operand itself is the six parameters' own storage when a build path installed
``ops/mm/packed_proj.attach``'s hook: one ``[sum(N_i), H]`` buffer that every member's ``.data``
points into, so the concatenation happens ONCE, at ``load()``, instead of on every forward.
``packed_view`` above is what runs when it cannot -- no hook installed, a member re-pointed into a
DDP bucket, a capture in progress -- and at the 9B it costs 24 ``aten::cat`` launches, 1.63 ms and
~2.3 GiB of copies per forward. Same bytes reach ``mm`` either way; only who wrote them changes.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from ..schema import GDN as GdnSpec
from ..schema import ModelConfig, SequenceContext
from .bindings import TP_COPY, OpTable, UnboundOpError, identity, require
from .linear import packed_view, row_parallel_fn, split_columns
from .norms import check_convention
from .vocabulary import gdn_vocabulary, torch_dtype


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
        #: The free-alias hook for the in_proj operand. ``None`` until a build path calls
        #: ``ops/mm/packed_proj.attach``; it returns the ``[sum(N_i), H]`` buffer or ``None``, and
        #: ``None`` means "``packed_view``", i.e. the literal per-forward ``cat``.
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
        owned = table["gdn.core"].subsumes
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
        """The in_proj members, in the order ``packed_view`` concatenates them.

        Read by ``ops/mm/packed_proj.attach`` (duck-typed; ``common/`` may not import ``ops/``). The
        order IS the layout: ``split_columns`` reads the same tuple back off the GEMM output, and an
        engine's fused core consumes ``q|k|v`` as adjacent column views of it.
        """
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
