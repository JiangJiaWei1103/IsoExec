"""SM90 norm APIs backed by graph-capturable C++ forward/autograd entry points without device synchronization.
Operands are bf16 with unit normalized stride, weights bf16/fp32, and supported widths are multiples of 256, 128 or 384.
Residual-add norm first rounds x+residual to bf16; gated norm accepts [T,hv,N] and returns [T,hv*N]."""

from __future__ import annotations

# The recipe version is DECLARED in spec.py and imported here, never restated. The import runs in
# this direction because spec.py must stay import-light -- reading op metadata may not load a
# kernel -- so it cannot import this module, while this module already depends on the package.
from isoexec.ops.norms.norms_sm90._extension import extension
from isoexec.ops.norms.norms_sm90.spec import RECIPE_VERSION


def supported_width(n: int) -> bool:
    """Forward recipe v1 widths (mirrors ``csrc/plan.h::fwd_supported`` without building anything)."""
    return n > 0 and (n % 256 == 0 or n in (128, 384))


def rms_norm(x, weight, eps: float, zero_centered: bool):
    return extension().rms_norm(x, weight, eps, zero_centered)


def add_rms_norm(x, residual, weight, eps: float, zero_centered: bool):
    return extension().add_rms_norm(x, residual, weight, eps, zero_centered)


def gated_rms_norm(x, z, weight, eps: float, zero_centered: bool = True):
    return extension().gated_rms_norm(x, z, weight, eps, zero_centered)


def recipe(n: int):
    """``(fwd_lanes, fwd_chunks, bwd_lanes, bwd_chunks)`` for width ``n``; the first two are the recipe."""
    return extension().recipe(n)


__all__ = ["RECIPE_VERSION", "add_rms_norm", "gated_rms_norm", "recipe", "rms_norm", "supported_width"]
