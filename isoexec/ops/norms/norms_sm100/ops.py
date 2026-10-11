"""SM100 norm APIs backed by graph-capturable C++ forward/autograd entry points without device synchronization."""

from __future__ import annotations

from isoexec.ops.norms.norms_sm100._extension import extension
from isoexec.ops.norms.norms_sm100.spec import RECIPE_VERSION, RECIPE_VERSIONS


def supported_width(n: int) -> bool:
    """Forward recipe v1 widths (mirrors ``csrc/plan.h::fwd_supported`` without building anything)."""
    return n > 0 and (n % 256 == 0 or n in (128, 384))


def rms_norm(x, weight, eps: float, zero_centered: bool):
    return extension().rms_norm(x, weight, eps, zero_centered)


def rms_norm_round_scale(x, weight, eps: float):
    """``weight * rms_norm(x, ones)`` bitwise (bf16(x * rstd) rounded, then the bf16 product rounded), forward only."""
    return extension().rms_norm_round_scale(x, weight, eps)


def add_rms_norm(x, residual, weight, eps: float, zero_centered: bool):
    return extension().add_rms_norm(x, residual, weight, eps, zero_centered)


def gated_rms_norm(x, z, weight, eps: float, zero_centered: bool = True):
    return extension().gated_rms_norm(x, z, weight, eps, zero_centered)


def recipe(n: int):
    """``(fwd_lanes, fwd_chunks, bwd_lanes, bwd_chunks)`` for width ``n``; the first two are the recipe."""
    return extension().recipe(n)


def active_recipe(n: int):
    """``(version, L, K, chain)``: which forward recipe width ``n`` folds with right now."""
    return extension().active_recipe(n)


def recipe_default(n: int) -> int:
    """The SHIPPED forward recipe version for width ``n`` (``csrc/plan.h::fwd_recipe_default``)."""
    return extension().recipe_default(n)



__all__ = ["RECIPE_VERSION", "RECIPE_VERSIONS", "active_recipe", "add_rms_norm", "gated_rms_norm",
           "recipe", "recipe_default", "rms_norm", "rms_norm_round_scale", "supported_width"]
