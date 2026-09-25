"""SM90 RoPE and fused q/k-norm + RoPE: table builder, forward API, autograd.

Numerical recipe ``rope_sm90`` version 1 (full statement in README.md). The recipe is a function of a
token's own inputs, its absolute position(s) and the model constants only; the execution plan (grid,
rows per block, units per thread) varies with shape and never changes a bit.

* ``build_table``: fp32 cos/sin rows for positions ``[0, max_positions)``, computed once per model on
  the device from host-double ``inv_freq`` (device libm double cos/sin, one RN narrowing).
* ``rope``: in-kernel position lookup (1-D or MRoPE ``[3, T]``), fp32 rotation, one RN narrowing.
* ``qk_norm_rope``: fp32 balanced-tree sum of squares, ``1/sqrt``, ``(x*inv)*(1+w)``, fp32 rotation,
  one RN narrowing.

Validation, the execution plan and output allocation live in the C++ entry points (one extension call
per op). A request the kernels do not schedule (e.g. ``rotary_dim % 4 != 0``, qk ``head_dim`` not in
{64, 128, 256}) runs the torch transcription of the same recipe (``reference.py``) -- same bits, slower.

Backward kernels are correct fp32 calculus and make no invariance claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# The recipe version is DECLARED in spec.py and imported here, never restated. The import runs in
# this direction because spec.py must stay import-light -- reading op metadata may not load a
# kernel -- so it cannot import this module, while this module already depends on the package.
from . import reference as _ref
from ._extension import extension
from .spec import RECIPE_VERSION

__all__ = ["RECIPE_VERSION", "RopeTable", "build_table", "qk_norm_rope", "rope"]

# Backward only: weight-gradient partials are accumulated over 2**_GRAD_SHIFT tokens with atomic adds,
# then summed. H100, T=20480, 4+1 heads: shift 0 -> 0.20 + 0.058 ms, shift 4 -> 0.168 + 0.018 ms.
_GRAD_SHIFT = 4


@dataclass(frozen=True, eq=False)
class RopeTable:
    """Per-model cos/sin table. ``table[p] = [cos_0..cos_{h-1} | sin_0..sin_{h-1}]`` fp32, ``h = rotary_dim/2``."""

    table: torch.Tensor
    rotary_dim: int
    theta: float
    m1: int = 0  # MRoPE: bit j set -> column j reads position axis 1
    m2: int = 0  # MRoPE: bit j set -> column j reads position axis 2

    @property
    def max_positions(self) -> int:
        return self.table.shape[0]


def build_table(theta: float, rotary_dim: int, max_positions: int, device, *, mrope_section=None,
                mrope_interleaved: bool = False) -> RopeTable:
    """Build the table for positions ``[0, max_positions)``. Positions outside it are a device assert."""
    inv = torch.tensor(_ref.inv_freq_double(theta, rotary_dim), dtype=torch.float64, device=device)
    table = torch.empty((int(max_positions), rotary_dim), dtype=torch.float32, device=device)
    extension().table(inv, table, 0)
    m1, m2 = _ref.mrope_masks(rotary_dim, mrope_section, bool(mrope_interleaved))
    return RopeTable(table, rotary_dim, float(theta), m1, m2)


# ---------------------------------------------------------------------------------------------------
# rope
# ---------------------------------------------------------------------------------------------------
def _rope_raw(q, k, positions, tab: RopeTable, in_i: bool, out_i: bool, transpose: bool):
    out = extension().rope(q, k, positions, tab.table, tab.m1, tab.m2, in_i, out_i, transpose, False)
    if out:
        return out[0], out[1]
    _check_positions(positions, q.shape[0])
    f = lambda x: _ref.rope_recipe(x, positions, tab.table, tab.m1, tab.m2, in_interleaved=in_i,  # noqa: E731
                                   out_interleaved=out_i, transpose=transpose)
    return f(q), (None if k is None else f(k))


def _check_positions(positions, T):
    if not isinstance(positions, torch.Tensor) or positions.dtype != torch.int64:
        raise ValueError("positions must be an int64 tensor")
    if not ((positions.ndim == 1 and positions.shape[0] == T) or (positions.ndim == 2 and positions.shape == (3, T))):
        raise ValueError(f"positions must be [T] or [3, T], got {tuple(positions.shape)} for T={T}")


class _RopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, positions, tab, in_i, out_i):
        ctx.meta = (positions, tab, in_i, out_i, q.shape, None if k is None else k.shape, q.dtype, q.device)
        return _rope_raw(q, k, positions, tab, in_i, out_i, False)

    @staticmethod
    def backward(ctx, dq, dk):
        positions, tab, in_i, out_i, qs, ks, dtype, device = ctx.meta
        if dq is None:
            dq = torch.zeros(qs, dtype=dtype, device=device)
        if ks is not None and dk is None:
            dk = torch.zeros(ks, dtype=dtype, device=device)
        gq, gk = _rope_raw(dq, dk if ks is not None else None, positions, tab, out_i, in_i, True)
        return gq, gk, None, None, None, None


_STYLES = {"neox": False, "interleaved": True}


def rope(q: torch.Tensor, k: torch.Tensor | None, positions: torch.Tensor, table: RopeTable, *,
         style: str = "neox", out_style: str | None = None, inplace: bool = False):
    """Rotate ``q [T, Hq, D]`` and ``k [T, Hk, D]`` over their first ``table.rotary_dim`` lanes.

    Either operand may be a strided view with unit last stride. ``style`` is the input pair layout
    ("neox" rotate-half or "interleaved"), ``out_style`` the output layout (default: the same). Lanes
    ``>= rotary_dim`` are bit copies. Returns new tensors, or with ``inplace=True`` (no autograd, same
    layouts, operands on even element offsets) rotates ``q``/``k`` in place and returns them; the bits are
    identical either way. Differentiable in ``q`` and ``k``.
    """
    in_i = _STYLES[style]
    out_i = in_i if out_style is None else _STYLES[out_style]
    if inplace:
        if torch.is_grad_enabled() and (q.requires_grad or (k is not None and k.requires_grad)):
            raise ValueError("rope(inplace=True) records no autograd node")
        out = extension().rope(q, k, positions, table.table, table.m1, table.m2, in_i, out_i, False, True)
        if not out:
            raise ValueError("rope(inplace=True) needs equal in/out layouts, rotary_dim % 4 == 0 and operands "
                             "on even element offsets of 4-byte aligned storage")
        return q, k
    if torch.is_grad_enabled() and (q.requires_grad or (k is not None and k.requires_grad)):
        return _RopeFn.apply(q, k, positions, table, in_i, out_i)
    return _rope_raw(q, k, positions, table, in_i, out_i, False)


# ---------------------------------------------------------------------------------------------------
# fused q/k norm + rope
# ---------------------------------------------------------------------------------------------------
def _qk_fwd_raw(q, k, wq, wk, positions, tab, eps, zc, want_inv):
    table = None if tab is None else tab.table
    m1, m2 = (0, 0) if tab is None else (tab.m1, tab.m2)
    out = extension().qknorm_rope_forward(q, k, wq, wk, positions if tab is not None else None, table, m1, m2,
                                          float(eps), zc, want_inv)
    if out:
        return out[0], out[1], out[2]
    if tab is not None:
        _check_positions(positions, q.shape[0])
    yq, iq = _ref.qk_norm_rope_recipe(q, wq, positions, table, eps, m1, m2, zero_centered=zc)
    yk, ik = _ref.qk_norm_rope_recipe(k, wk, positions, table, eps, m1, m2, zero_centered=zc)
    return yq, yk, (torch.cat((iq, ik), dim=1).contiguous() if want_inv else None)


class _QKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, wq, wk, positions, tab, eps, zc):
        yq, yk, inv = _qk_fwd_raw(q, k, wq, wk, positions, tab, eps, zc, True)
        ctx.save_for_backward(q, k, wq, wk, inv)
        ctx.meta = (positions, tab, eps, zc)
        return yq, yk

    @staticmethod
    def backward(ctx, dyq, dyk):
        q, k, wq, wk, inv = ctx.saved_tensors
        positions, tab, eps, zc = ctx.meta
        if dyq is None:
            dyq = torch.zeros_like(q)
        if dyk is None:
            dyk = torch.zeros_like(k)
        needs = ctx.needs_input_grad
        want_w = needs[2] or needs[3]
        table = None if tab is None else tab.table
        m1, m2 = (0, 0) if tab is None else (tab.m1, tab.m2)
        out = extension().qknorm_rope_backward(dyq, dyk, q, k, wq, wk, inv, positions if tab is not None else None,
                                               table, m1, m2, zc, want_w, _GRAD_SHIFT)
        if not out:
            return _qk_backward_autograd(q, k, wq, wk, positions, tab, eps, zc, dyq, dyk, needs)
        dxq, dxk, gwq, gwk = out
        return (dxq if needs[0] else None, dxk if needs[1] else None, gwq if needs[2] else None,
                gwk if needs[3] else None, None, None, None, None)


def _qk_backward_autograd(q, k, wq, wk, positions, tab, eps, zc, dyq, dyk, needs):
    """Declined-shape backward: fp32 autograd through the calculus (no invariance claim)."""
    rot = 0 if tab is None else tab.rotary_dim
    with torch.enable_grad():
        ins = [t.detach().float().requires_grad_(True) for t in (q, k, wq, wk)]
        cos = sin = None
        if rot:
            cos, sin = _ref.gather_cos_sin(tab.table, positions, tab.m1, tab.m2)
        yq = _ref.qk_norm_rope_float64(ins[0], ins[2], cos, sin, float(eps), rot, zc)
        yk = _ref.qk_norm_rope_float64(ins[1], ins[3], cos, sin, float(eps), rot, zc)
        grads = torch.autograd.grad((yq, yk), ins, (dyq.float(), dyk.float()))
    dtypes = (q.dtype, k.dtype, wq.dtype, wk.dtype)
    return tuple(g.to(dt) if n else None for g, dt, n in zip(grads, dtypes, needs[:4])) + (None,) * 4


def qk_norm_rope(q: torch.Tensor, k: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, positions: torch.Tensor | None,
                 table: RopeTable | None, eps: float, *, zero_centered: bool = True):
    """Per-head RMSNorm (``(x*inv)*(1+w)`` when ``zero_centered`` else ``(x*inv)*w``) followed by partial
    neox RoPE over the first ``table.rotary_dim`` lanes, on ``q [T, Hq, d]`` and ``k [T, Hk, d]``.

    ``table=None`` is the norm alone. Returns new tensors in the operand dtype. Differentiable in q, k,
    wq, wk.
    """
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or wq.requires_grad or wk.requires_grad):
        return _QKNormRopeFn.apply(q, k, wq, wk, positions, table, float(eps), bool(zero_centered))
    yq, yk, _ = _qk_fwd_raw(q, k, wq, wk, positions, table, eps, bool(zero_centered), False)
    return yq, yk
