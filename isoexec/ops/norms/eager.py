"""The eager torch norms the trainer runs where no fused recipe is selected.

These three are the PRODUCTION callables of ``norms.rms.*``, ``norms.qk``, ``norms.mla`` and
``norms.gated_out`` -- the ``eager_zero_centered`` / ``eager_torch_rms`` / ``eager`` impls
``ops/norms/norms_sm90/spec.py`` declares -- not references. ``ops/norms/reference.py`` states the same
arithmetic in readable plain torch for the L0/L1 comparison; this states it the way the trainer
runs it, which is ``torch.nn.functional.rms_norm`` and nothing else.

They lived in ``runtimes/eager/host.py`` until the resolvers moved beside their families. A host is
where a table is ASSEMBLED, not where arithmetic lives, and ``nn -> runtimes`` is a forbidden edge
with no exemption, so a component tier resolving ``norms.rms.pre_attn`` could not reach them there
at all. The bodies are unchanged, character for character.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The zero-centred torch RMSNorm (``rms_norm(x) * (1 + w)``): the trainer's input/pre-mlp/final
    norms and (per head) q/k norms."""
    return F.rms_norm(x, (x.shape[-1],), None, eps) * (1.0 + w)


def rms_plain(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The registered plain-gamma torch RMSNorm convention."""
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
