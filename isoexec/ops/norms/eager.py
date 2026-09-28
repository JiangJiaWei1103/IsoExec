"""Eager RMS, q/k and gated norm expressions retained for incumbent comparison fixtures."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The zero-centred torch RMSNorm (``rms_norm(x) * (1 + w)``): the trainer's input/pre-mlp/final
    norms and (per head) q/k norms."""
    return F.rms_norm(x, (x.shape[-1],), None, eps) * (1.0 + w)


def rms_plain(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The plain-gamma torch RMSNorm expression used by incumbent fixtures."""
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def gated_out_norm_zero_centered(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply zero-centered RMS normalization and the FP32 SiLU gate before one BF16 output round."""
    T, hv, dv = x.shape
    x_dtype = x.dtype
    x2 = x.reshape(-1, dv)
    y = F.rms_norm(x2, (dv,), None, eps) * (1.0 + w)
    gate = z.reshape(-1, dv)
    y = y * F.silu(gate.float())
    y = y.to(x_dtype)
    return y.reshape(T, hv * dv)


__all__ = ["gated_out_norm_zero_centered", "rms_plain", "rms_zero_centered"]
