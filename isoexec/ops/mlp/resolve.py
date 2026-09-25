"""Which activation serves ``mlp.act`` on the live arch.

One op, one implementation, and the ``activation`` fact is a DOMAIN CHECK rather than a selection:
``silu_mul`` is the only activation this family states, and ``swiglu_clamp`` / ``situ_glu`` /
``minimax_ab`` are reserved and deliberately unregistered so that an activation with no impl refuses
the build instead of guessing (``spec.py``).

The activation is not recorded as an input anywhere. It is not a value handed to the callable, it is
WHICH callable this is, and ``(impl, version)`` already says that -- restating it beside the
resolution is the second copy that drifts.
"""

from __future__ import annotations

from typing import Any

from .._resolve import refuse, resolution

#: The activations this family implements, as ``name -> impl id``. The names are the ones
#: ``nn/mlp.py::ACTIVATIONS`` and ``schema``'s ``Mlp.activation`` use.
ACTIVATIONS: dict[str, str] = {"silu_mul": "eager", "silu": "eager"}


def resolve(op: str, *, site: str, activation: str = "silu_mul", **unused: Any):
    """The dense MLP activation on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("activation",))
    if op != "mlp.act":
        raise refuse(op, site=site, asked={}, on_offer=("mlp.act",), why="the mlp family states one op id.")
    impl = ACTIVATIONS.get(activation)
    if impl is None:
        raise refuse(op, site=site, asked={"activation": activation}, on_offer=tuple(ACTIVATIONS),
                     why="an activation with no registered impl refuses the build rather than guessing.")
    from .eager import silu_mul_megatron

    return resolution(op, impl, silu_mul_megatron, provider="ops.mlp", site=site)


__all__ = ["ACTIVATIONS", "resolve"]
