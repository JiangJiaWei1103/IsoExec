"""Resolve the supported silu_mul activation, refusing reserved activation kinds.
The implementation identity determines the activation; it is not a separate input."""

from __future__ import annotations

from typing import Any

from isoexec.ops._resolve import refuse, resolution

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
    from isoexec.ops.mlp.eager import silu_mul_megatron

    return resolution(op, impl, silu_mul_megatron, provider="ops.mlp", site=site)


__all__ = ["ACTIVATIONS", "resolve"]
