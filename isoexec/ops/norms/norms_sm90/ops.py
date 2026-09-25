"""SM90 norm family, recipe version 1 (README.md "Numerical contract").

Each function is one call into the C++ extension: argument normalization, allocation and (when a
gradient is required) the C++ ``torch::autograd::Function`` all live there, so eager host overhead is
one pybind frame. Nothing synchronizes with the device; every entry point is CUDA-graph capturable.

* ``rms_norm(x, w, eps, zero_centered)``          ``y = x * rstd * g``, ``g = w`` or ``1 + w``.
* ``add_rms_norm(x, residual, w, eps, zc)``       ``h = rnd_bf16(x + residual)``; returns ``(norm(h), h)``.
* ``gated_rms_norm(x, z, w, eps, zc)``            GatedDeltaNet output norm, ``x, z: [T, hv, N]`` ->
                                                  ``[T, hv*N]``; ``w=None`` drops the weight.

Operands are bfloat16 CUDA tensors with a unit stride on the normalized dimension (other strides are
free; misaligned or strided rows are copied); weights are bfloat16 or float32. Supported widths
(recipe v1): ``N % 256 == 0``, ``N == 128`` and ``N == 384``.
"""

from __future__ import annotations

# The recipe version is DECLARED in spec.py and imported here, never restated. The import runs in
# this direction because spec.py must stay import-light -- reading op metadata may not load a
# kernel -- so it cannot import this module, while this module already depends on the package.
from ._extension import extension
from .spec import RECIPE_VERSION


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
