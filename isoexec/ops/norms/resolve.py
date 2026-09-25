"""Which norm kernel serves a ``norms.*`` op id on the live arch.

A norm has exactly two facts and both of them SELECT.

``convention`` is how the gamma is HELD -- ``rms`` holds gamma, ``rms_zero_centered`` holds
``gamma - 1`` and the kernel applies ``1 + w``. They are two functions of one checkpoint, not a flag
on one function, and running the wrong one over the right bytes is the +-1 checkpoint-mapping bug
class: plausible numbers, found at step 300. So a convention nothing on this arch states is a
refusal here, by name, exactly as ``ops/norms/reference.py::NORM_CONVENTIONS`` refuses it on the
non-accelerator side.

``width`` is the normalized dimension. Recipe v1 has a forward for ``N % 256 == 0``, ``N == 128`` and
``N == 384`` and for no other width, and the refusal is the same one ``norms_sm90/integration.bind``
raises when it checks the model's widths against ``supported_width``: a model with a 32-wide GDN
out-norm has no SM90 norm, and answering with the eager torch statement instead would be a silent
downgrade on hardware that has a proven kernel for the widths it does serve.

``norms.qk`` IS A ROPE QUESTION on this arch, and this module asks it rather than answering it.
``ops/attention/rope_sm90`` ships ONE kernel that normalizes q and k and rotates them, declares it
on both ``norms.qk`` and ``rope.apply``, and ``integration.bind`` installs it under ``norms.qk``
while REMOVING the standalone ``rope.apply`` entry -- the table's shape is the ownership statement.
The resolver makes the same statement with :attr:`OpResolution.owns`, so a component that resolves
``norms.qk`` and finds ``rope.apply`` among the ops it owns knows not to resolve the rotation
separately. The callable it gets back is the fused one, with the fused signature
(``fn(q, k, wq, wk, eps, *, seq, rotary, spec)``), which is the same callable the host table binds.

Nothing here imports a kernel at module scope, and neither does reading ``spec.py``: the imports
below are function-local so that importing this family -- to read op metadata on a CPU box, or
inside the vLLM plugin before a device is chosen -- selects no architecture.
"""

from __future__ import annotations

from typing import Any

from .._resolve import OpResolution, integration, kernel_package, package_module, provider_of, refuse, resolution

#: The three site-typed RMS stages and the latent norm, and the conventions each admits on an
#: accelerator. Written out rather than read off the kernel, because a domain is a statement: the
#: SM90 recipe serves either gamma convention and the MLA latent norm runs only the plain one, which
#: is what ``ops/norms/norms_sm90/spec.py`` declares and what this has to agree with.
RMS_STAGES: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
RMS_CONVENTIONS: tuple[str, ...] = ("rms", "rms_zero_centered")
MLA_CONVENTIONS: tuple[str, ...] = ("rms",)
GATED_CONVENTIONS: tuple[str, ...] = ("gated_rms_zero_centered",)

#: The convention the fused q/k-norm-plus-rope kernel serves, and the one the eager q/k norm does.
#: ``rope_sm90/integration.bind`` refuses a row whose q/k norm is not zero-centred and nothing else
#: on this arch states a plain-gamma q/k norm, so asking for one refuses rather than falling back.
QK_CONVENTIONS: tuple[str, ...] = ("rms_zero_centered",)

#: The eager torch q/k norm, for an arch whose rope seam ships no fused kernel. Its impl id is
#: ``ops/norms/norms_sm90/spec.py``'s, and its callable is ``ops/norms/eager.py``'s -- the same pair
#: ``runtimes/eager/host.py`` binds before the rope seam retags it.
QK_EAGER_IMPL = "eager_zero_centered"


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
                f"fallback (ops/norms/norms_sm90/integration.py::bind refuses the same width)."
            ),
        )


def _fused_qk(site: str, *, convention: str) -> OpResolution | None:
    """The rope seam's fused q/k-norm-plus-rope kernel, or ``None`` if this arch's seam has none."""
    from .._dispatch import selected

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
        # component must not resolve one; saying so here is the same statement `bind` makes by
        # removing the table's `rope.apply` entry.
        owns={"norms.qk": impl, "rope.apply": impl},
    )


def resolve(op: str, *, site: str, convention: str | None = None, width: int | None = None, **unused: Any):
    """The norm kernel serving ``op`` at ``convention`` and ``width`` on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("convention", "width"),
                     why="the norms resolver selects on the gamma convention and the normalized width.")
    # The fused q/k-norm-plus-rope kernel is the ROPE seam's, so it is asked for before this
    # family's own package is named: an arch whose rope seam ships the fused recipe serves
    # ``norms.qk`` out of it whatever the norms seam selects.
    if op == "norms.qk":
        fused = _fused_qk(site, convention=convention)
        if fused is not None:
            return fused

    package = kernel_package("norms", op=op, site=site)
    integ = integration(package)

    if op == "norms.qk":
        if convention not in QK_CONVENTIONS:
            raise refuse(op, site=site, asked={"convention": convention}, on_offer=QK_CONVENTIONS)
        from .eager import rms_zero_centered

        return resolution(op, QK_EAGER_IMPL, rms_zero_centered, provider=provider_of(package), site=site)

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
        if convention not in GATED_CONVENTIONS:
            raise refuse(op, site=site, asked={"convention": convention}, on_offer=GATED_CONVENTIONS)
        if width is None:
            raise refuse(op, site=site, asked={"width": None}, on_offer="an integer width",
                         why="recipe v1 admits a closed set of widths, so it cannot be selected without one.")
        _supported_width(package, width, op=op, site=site, recipe=f"ops/{package} gated recipe v1")
        return resolution(
            op, integ.GATED_IMPL, integ.gated(True), provider=provider_of(package), site=site
        )

    raise refuse(op, site=site, asked={}, on_offer=(*RMS_STAGES, "norms.qk", "norms.mla", "norms.gated_out"),
                 why="the norms family states these op ids and no others.")


__all__ = [
    "GATED_CONVENTIONS",
    "MLA_CONVENTIONS",
    "QK_CONVENTIONS",
    "QK_EAGER_IMPL",
    "RMS_CONVENTIONS",
    "RMS_STAGES",
    "resolve",
]
