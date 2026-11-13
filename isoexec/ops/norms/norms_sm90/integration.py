"""SM90 norm callable factories and implementation identities.

ops.norms.resolve validates width and gamma convention before selecting these
factories. The RMS and gated recipes have their own rounding schedules; unsupported
configurations cannot fall back to a different norm implementation.
"""

from __future__ import annotations

RMS_IMPL = "sm90_rms_v1"
GATED_IMPL = "sm90_gated_v1"
RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")


def rms(zero_centered: bool):
    """``norms.rms.*`` / ``norms.mla`` callable: ``fn(x, w, eps) -> y`` (same shape as ``x``)."""
    from isoexec.ops.norms.norms_sm90.ops import add_rms_norm, rms_norm

    def fn(x, w, eps):
        return rms_norm(x, w, eps, zero_centered)

    def add(x, residual, w, eps):
        return add_rms_norm(x, residual, w, eps, zero_centered)

    # The engine may combine its preceding BF16 add with this exact recipe.
    fn.add_rms_norm = add
    return fn


def gated(zero_centered: bool = True):
    """``norms.gated_out`` callable: ``fn(x [T, hv, dv], z [T, hv, dv], w, eps) -> [T, hv*dv]``."""
    from isoexec.ops.norms.norms_sm90.ops import gated_rms_norm

    def fn(x, z, w, eps):
        return gated_rms_norm(x, z, w, eps, zero_centered)

    return fn


__all__ = ["GATED_IMPL", "RMS_IMPL", "gated", "rms"]
