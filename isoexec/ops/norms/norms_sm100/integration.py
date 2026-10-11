"""SM100 norm callable factories and implementation identities."""

from __future__ import annotations

RMS_IMPL = "sm100_rms_v1"
GATED_IMPL = "sm100_gated_v1"
RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")


def rms(zero_centered: bool, width: int | None = None):
    """``norms.rms.*`` / ``norms.mla`` callable: ``fn(x, w, eps) -> y`` (same shape as ``x``)."""
    from isoexec.ops.norms.norms_sm100.ops import rms_norm

    def fn(x, w, eps):
        from isoexec.ops.norms.norms_sm100.ops import active_recipe
        n = x.shape[-1]
        if width is not None and n != width:
            raise ValueError(f"RMSNorm width {n} differs from its placed width {width}")
        expected = 2 if rms_impl(n) == "sm100_rms_v2" else 1
        if active_recipe(n)[0] != expected:
            raise ValueError("RMSNorm recipe changed after placement; clear the benchmark override")
        return rms_norm(x, w, eps, zero_centered)

    return fn


def gated(zero_centered: bool = True):
    """``norms.gated_out`` callable: ``fn(x [T, hv, dv], z [T, hv, dv], w, eps) -> [T, hv*dv]``."""
    from isoexec.ops.norms.norms_sm100.ops import gated_rms_norm

    def fn(x, z, w, eps):
        return gated_rms_norm(x, z, w, eps, zero_centered)

    return fn


__all__ = ["GATED_IMPL", "RMS_IMPL", "gated", "rms"]


def rms_impl(width: int) -> str:
    """Mirror the shipped width-only recipe table in csrc/plan.h without compiling."""
    return "sm100_rms_v2" if width in (1536, 4096, 5120, 7168) else RMS_IMPL
