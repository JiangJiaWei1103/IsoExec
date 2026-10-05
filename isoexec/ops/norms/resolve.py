"""Resolve norms by gamma convention and supported width without eager fallback on unsupported accelerator shapes.
SM90 q/k normalization owns the fused RoPE operation, recorded on BoundOp.owns; kernels import lazily."""

from __future__ import annotations

from typing import Any

from isoexec.core.bindings import BoundOp
from isoexec.ops._resolve import integration, kernel_package, package_module, provider_of, refuse, resolution

# Accelerator gamma domains: RMS stages admit both conventions; MLA latent norm admits plain gamma only.
RMS_STAGES: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
RMS_CONVENTIONS: tuple[str, ...] = ("rms", "rms_zero_centered")
MLA_CONVENTIONS: tuple[str, ...] = ("rms",)
GATED_CONVENTIONS: tuple[str, ...] = ("gated_rms_zero_centered",)

# The selected fused q/k norm supports zero-centered gamma only.
QK_CONVENTIONS: tuple[str, ...] = ("rms_zero_centered",)


def _supported_width(package: str, width: int, *, op: str, site: str, recipe: str) -> None:
    """Refuse a width recipe v1 has no forward for, naming the op, the width and the recipe.

    ``supported_width`` mirrors ``csrc/plan.h::fwd_supported`` without building anything, so asking
    it costs an import of the package's ``ops`` module and no kernel.
    """
    ops = package_module(package, "ops")
    if not ops.supported_width(int(width)):
        raise refuse(
            op,
            site=site,
            asked={"width": int(width)},
            on_offer="N % 256 == 0, N == 128, N == 384",
            why=(
                f"{recipe} has no forward for width {int(width)}; this model has no SM90 norm at this "
                f"site, and the eager torch statement is a different rounding schedule rather than a "
                f"fallback. The selected package's supported_width defines this domain."
            ),
        )


def _fused_qk(site: str, *, convention: str | None) -> BoundOp | None:
    """The rope seam's fused q/k-norm-plus-rope kernel, or ``None`` if this arch's seam has none."""
    from isoexec.ops._dispatch import selected

    package = selected("rope")
    if package is None:
        return None
    integ = integration(package)
    build = getattr(integ, "qk_norm_rope", None)
    impl = getattr(integ, "QK_IMPL", None)
    if build is None or impl is None:
        return None
    if convention not in QK_CONVENTIONS:
        raise refuse(
            "norms.qk",
            site=site,
            asked={"convention": convention},
            on_offer=QK_CONVENTIONS,
            why=(
                f"ops/{package} binds zero-centred q/k rows only, and no other package on this arch "
                f"states a q/k norm -- a plain-gamma gamma read by a zero-centred kernel is the +-1 "
                f"checkpoint-mapping bug class, so it refuses instead of falling back."
            ),
        )
    return resolution(
        "norms.qk",
        impl,
        build(),
        provider=provider_of(package),
        site=site,
        # ONE kernel, TWO op ids. The rotation has no standalone binding on this arch and the
        # component leaves the separate rotation slot optional because this binding owns it.
        owns={"norms.qk": impl, "rope.apply": impl},
    )


def resolve(op: str, *, site: str, convention: str | None = None, width: int | None = None,
            activation: str = "silu", **unused: Any):
    """The norm kernel serving ``op`` at ``convention`` and ``width`` on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("convention", "width"),
                     why="the norms resolver selects on the gamma convention and the normalized width.")
    if op == "norms.qk":
        fused = _fused_qk(site, convention=convention)
        if fused is not None:
            return fused
        raise refuse(
            op, site=site, asked={"convention": convention}, on_offer=(),
            why="The selected architecture has no fused q/k norm; reference execution requires OpTable(mode='reference').",
        )

    package = kernel_package("norms", op=op, site=site)
    integ = integration(package)

    if op in RMS_STAGES or op == "norms.mla":
        admitted = RMS_CONVENTIONS if op in RMS_STAGES else MLA_CONVENTIONS
        if convention not in admitted:
            raise refuse(op, site=site, asked={"convention": convention}, on_offer=admitted)
        if width is None:
            raise refuse(op, site=site, asked={"width": None}, on_offer="an integer width",
                         why="recipe v1 admits a closed set of widths, so it cannot be selected without one.")
        _supported_width(package, width, op=op, site=site, recipe=f"ops/{package} RMS recipe v1")
        return resolution(
            op, integ.RMS_IMPL, integ.rms(convention == "rms_zero_centered"),
            provider=provider_of(package), site=site,
        )

    if op == "norms.gated_out":
        if activation != "silu":
            raise refuse(op, site=site, asked={"activation": activation}, on_offer=("silu",),
                         why="the selected fused gated RMSNorm implements SiLU only; no silent gate substitution")
        if convention not in GATED_CONVENTIONS:
            raise refuse(op, site=site, asked={"convention": convention}, on_offer=GATED_CONVENTIONS)
        if width is None:
            raise refuse(op, site=site, asked={"width": None}, on_offer="an integer width",
                         why="recipe v1 admits a closed set of widths, so it cannot be selected without one.")
        _supported_width(package, width, op=op, site=site, recipe=f"ops/{package} gated recipe v1")
        return resolution(
            op, integ.GATED_IMPL, integ.gated(True), provider=provider_of(package), site=site,
            inputs={"activation": activation},
        )

    raise refuse(op, site=site, asked={}, on_offer=(*RMS_STAGES, "norms.qk", "norms.mla", "norms.gated_out"),
                 why="the norms family states these op ids and no others.")


__all__ = [
    "GATED_CONVENTIONS",
    "MLA_CONVENTIONS",
    "QK_CONVENTIONS",
    "RMS_CONVENTIONS",
    "RMS_STAGES",
    "resolve",
]
