"""Incumbent Q/K norm and RoPE composition, resolved once per binding."""

from __future__ import annotations

from typing import Callable

import torch

from isoexec.tests.incumbent.bindings import OpTable, UnboundOpError, require
from isoexec.core.rope import RotaryTables, ensure_rope_freqs, inv_freq, resolve_rope, rotary_freqs, stack_rope_tables
from isoexec.schema import Attn


QkRopeStage = Callable[..., "tuple[torch.Tensor, torch.Tensor]"]


def qk_rope_stage(table: OpTable, spec: Attn, rotary: RotaryTables, site: str) -> QkRopeStage:
    """Build fn(q, k, wq, wk, eps, seq) -> (q, k) from table ownership. Capture rotary
    configuration once and select either the fused stage or separate norm/rotation calls.
    """
    if "rope.apply" in table:
        rope = require(table, "rope.apply", f"{site}.positional")
        qk_norm = require(table, "norms.qk", f"{site}.qk_norm") if spec.qk_norm is not None else None
        # A positions-only binding reads ``seq.positions`` and ignores precomputed angles; asking
        # for them anyway would build the per-forward table for a kernel that never looks at it.
        positions_only = bool(getattr(rope, "positions_only", False))

        def stage(q, k, wq, wk, eps, seq):
            if qk_norm is not None:
                q = qk_norm(q, wq, eps)
                k = qk_norm(k, wk, eps)
            angles = None if positions_only else ensure_rope_freqs(seq, rotary)
            return rope(q, k, angles, style=rotary.style, rotary_dim=rotary.rotary_dim, seq=seq)

        stage.op_ids = ("rope.apply", "norms.qk") if qk_norm is not None else ("rope.apply",)
        return stage

    if spec.qk_norm is None:
        raise UnboundOpError(
            f"{site}.positional: op id 'rope.apply' has no binding and this row has no q/k norm for a "
            f"fused kernel to own it (bound: {table.op_ids()})"
        )
    fused = require(table, "norms.qk", f"{site}.qk_norm")

    def fused_stage(q, k, wq, wk, eps, seq):
        return fused(q, k, wq, wk, eps, seq=seq, rotary=rotary, spec=spec)

    fused_stage.op_ids = ("norms.qk",)
    return fused_stage


__all__ = [
    "QkRopeStage",
    "RotaryTables",
    "ensure_rope_freqs",
    "inv_freq",
    "qk_rope_stage",
    "resolve_rope",
    "rotary_freqs",
    "stack_rope_tables",
]
