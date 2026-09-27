"""The q/k norm + rotation STAGE of a softmax row: one callable, read off the host table once.

The q/k norm and the rotation are ONE stage of a softmax row, and some rope packages ship ONE kernel
for it. The mixer therefore resolves one callable rather than deciding, per construction, whether
the table in front of it happens to be the fused shape.

The positional system itself -- the angle tables and their per-forward carry -- is
``core/rope.py``, and is re-exported below so this module's own readers keep one import.
"""

from __future__ import annotations

from typing import Callable

import torch

from isoexec.tests.incumbent.bindings import OpTable, UnboundOpError, require
from isoexec.core.rope import RotaryTables, ensure_rope_freqs, inv_freq, resolve_rope, rotary_freqs, stack_rope_tables
from isoexec.schema import Attn


QkRopeStage = Callable[..., "tuple[torch.Tensor, torch.Tensor]"]


def qk_rope_stage(table: OpTable, spec: Attn, rotary: RotaryTables, site: str) -> QkRopeStage:
    """The ONE callable a softmax row runs for its q/k norm + rotation:
    ``fn(q, k, wq, wk, eps, seq) -> (q, k)``.

    WHICH kernels that is, is the TABLE's statement and is read here ONCE, at bind time. A rope
    package whose kernel spans both halves (``ops/attention/rope_sm90``, selected by arch) takes
    ``rope.apply`` off the table when it binds the fused entry, and ``OpTable`` already guarantees
    that an op a binding owns is bound nowhere else -- so "is ``rope.apply`` bound" is the
    ownership question itself, answered from the authority, rather than a re-derivation of it out
    of the digest metadata (``owns``) that the mixer used to perform on every construction.

    ``rotary`` and ``spec`` are the row's construction-time facts and are closed over, so the caller
    hands over tensors only and the same stage object serves every forward until ``bind()`` runs
    again.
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
