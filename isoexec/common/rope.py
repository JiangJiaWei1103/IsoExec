"""Positional system: an ``Attn`` row's rope facts -> a pure function ``positions -> angles``
(design 02 section 3).

The resolver is construction-time and torch-only: a row's ``rope_theta`` / ``partial_rotary`` /
``rope_style`` resolve to an fp32 angle-table function of the position tensor (``rope.apply``
bindings take cos/sin of it -- where and in which dtype cos/sin are rounded is the binding's pinned
rounding schedule). The tables are content-addressed by those three fields, which hash into the
config digest, and carry no state at all. ``style`` ("neox" | "interleaved") is DATA passed to the
``rope.apply`` binding, never inferred.

THE TABLE IS COMPUTED ONCE PER FORWARD, NOT ONCE PER ROW. ``rotary_freqs`` is
``arange -> div -> pow -> reciprocal -> mul -> _to_copy -> outer``: EIGHT kernel launches. A per-row
recompute therefore costs 8 launches per extra attention row -- +56/forward on the 9B, measured
(`launch-audit`, §2.3). An earlier docstring here claimed "two tiny fp32 launches and no lifetime to
reason about"; that reasoning is what deleted the hoist, and it was wrong by 4x.

So the table is computed once and CARRIED, on the field ``SequenceContext.rope_freqs``, filled
through ``ensure_rope_freqs`` below. That is an explicit dataclass field with a stated lifetime (one
forward), not a memo keyed on a tensor's identity and not an attribute set on a tensor. Every
attention row of a shipped model shares ``(rope_theta, rotary_dim, rope_style)``; ``stack_rope_tables``
asserts it at build so a model that ever disagreed would REFUSE rather than silently serve row 0's
angles to row 5.

Text positions use the original one-dimensional outer product. Explicit multimodal positions
``[3,T]`` select temporal, height and width coordinates by the checkpoint's MRoPE sections;
selection happens in this one-per-forward table, before either rope.apply twin reads it.

``qk_rope_stage`` at the bottom is the other half of the positional system: the q/k norm and the
rotation are ONE stage of a softmax row, and some rope packages ship ONE kernel for it. The mixer
therefore resolves one callable rather than deciding, per construction, whether the table in front
of it happens to be the fused shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..schema import Attn, ModelConfig, SequenceContext
from ..core.bindings import OpTable, UnboundOpError, require


@dataclass(frozen=True)
class RotaryTables:
    rotary_dim: int  # dims rotated (first rotary_dim of head_dim)
    style: str  # "neox" | "interleaved"
    theta: float
    fn: Callable[[torch.Tensor], torch.Tensor]  # positions[T] or [3,T] -> angles [T, rotary_dim//2] fp32

    def __call__(self, positions: torch.Tensor) -> torch.Tensor:
        """The fp32 angle table of ``positions``: a pure function of (positions, theta, rotary_dim)."""
        return self.fn(positions)


def inv_freq(theta: float, rotary_dim: int, device=None) -> torch.Tensor:
    """``1 / theta^(2i/rotary_dim)`` for i in [0, rotary_dim/2) in fp32 -- Megatron/HF's formula
    (fp32 ``arange`` divided by the dim, then ``theta ** (.)``)."""
    if rotary_dim % 2:
        raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
    ar = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
    return 1.0 / (theta ** (ar / rotary_dim))


def rotary_freqs(positions: torch.Tensor, theta: float, rotary_dim: int) -> torch.Tensor:
    """``positions[:, None] * inv_freq[None, :]`` in fp32 -> [T, rotary_dim/2]."""
    f = inv_freq(theta, rotary_dim, device=positions.device)
    return torch.outer(positions.to(torch.float32), f)


def resolve_rope(spec: Attn) -> RotaryTables:
    """The angle table of one softmax row. Every ``Attn`` ropes -- a row that did not would be a
    different kind, and no shipped model has one."""
    rotary_dim = spec.rotary_dim
    if rotary_dim <= 0 or rotary_dim > spec.head_dim or rotary_dim % 2:
        raise ValueError(
            f"partial_rotary {spec.partial_rotary} gives rotary_dim {rotary_dim} for head_dim {spec.head_dim}"
        )
    theta = float(spec.rope_theta)

    def fn(positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim == 1:
            return rotary_freqs(positions, theta, rotary_dim)
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError(f"positions: expected [T] or [3,T], got {tuple(positions.shape)}")
        sections = spec.mrope_section
        if sections is None or len(sections) != 3 or sum(sections) != rotary_dim // 2:
            raise ValueError("mrope_section: [3,T] positions require three sections covering rotary_dim/2")
        f = inv_freq(theta, rotary_dim, device=positions.device)
        freqs = positions.to(torch.float32)[:, :, None] * f[None, None, :]
        if spec.mrope_interleaved:
            # Pinned Qwen3.5 layout: T is the base; H/W replace their interleaved columns.
            result = freqs[0]
            for axis in (1, 2):
                if 3 * (sections[axis] - 1) + axis >= rotary_dim // 2:
                    raise ValueError("mrope_section: interleaved H/W columns exceed rotary_dim/2")
                columns = slice(axis, sections[axis] * 3, 3)
                result[:, columns] = freqs[axis, :, columns]
            return result
        chunks = freqs.split(sections, dim=-1)
        return torch.cat([chunk[axis] for axis, chunk in enumerate(chunks)], dim=-1)

    return RotaryTables(rotary_dim=rotary_dim, style=spec.rope_style, theta=theta, fn=fn)


def stack_rope_tables(cfg: ModelConfig) -> RotaryTables | None:
    """The ONE angle table every softmax row of ``cfg`` shares, or ``None`` for a model with no
    softmax row (``Stack`` calls this at construction).

    REFUSES a config whose attention rows disagree on theta, rotary dimension/style or MRoPE sections.
    No shipped model has such a row, and the per-forward table below is only correct because none
    does -- so the disagreement has to be a refusal here, not a silent per-row recompute discovered
    as a numerics bug later. A model that genuinely needs two rope schedules needs a field per row
    on ``SequenceContext`` and a call site that knows which is which; that is a change, not a flag.
    """
    specs = [m for m, _ in cfg.layers if isinstance(m, Attn)]
    if not specs:
        return None
    keys = {(float(s.rope_theta), int(s.rotary_dim), s.rope_style, s.mrope_section, s.mrope_interleaved) for s in specs}
    if len(keys) > 1:
        raise ValueError(
            f"{cfg.model_id}: attention rows disagree on (rope_theta, rotary_dim, rope_style, mrope_section, mrope_interleaved) "
            f"{sorted(keys, key=repr)}; the per-forward rope table assumes one schedule per model"
        )
    return resolve_rope(specs[0])


def ensure_rope_freqs(seq: SequenceContext, tables: RotaryTables) -> torch.Tensor:
    """``seq.rope_freqs``, computing it from ``seq.positions`` if this is the forward's first ask.

    The ONE place that fills the field, and the only mutation the unified model performs on a
    ``SequenceContext``. ``Stack.forward`` calls it before the layer loop, which is where it belongs;
    ``Attention.forward`` calls it too, so a host that drives the layer loop itself (the Megatron and
    FSDP2 stage modules do) gets the same one-per-forward table without changing -- the first row
    computes, the rest read. Both call sites hand it the same ``tables``: ``stack_rope_tables``
    refused the config where they could differ.

    The write is idempotent within a forward and a host builds a fresh context per forward, so there
    is no invalidation boundary: a caller who overwrote ``positions`` in place and re-used the SAME
    context object would have to re-use the object, which no host does and which the field's
    docstring forbids.
    """
    freqs = seq.rope_freqs
    if freqs is None:
        freqs = tables(seq.positions)
        seq.rope_freqs = freqs
    return freqs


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
