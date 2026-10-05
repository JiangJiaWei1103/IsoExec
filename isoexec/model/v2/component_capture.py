"""Explicit exact-class registration for opaque Component capture boundaries."""

from typing import cast

from torch import nn

import isoexec.nn as inn


_BUILTINS = frozenset(cast(type[inn.Component], getattr(inn, name)) for name in inn.COMPONENTS)
_REGISTERED: dict[type[inn.Component], object] = {kind: kind.forward for kind in _BUILTINS}


def register_capture_component(kind: type[inn.Component]) -> type[inn.Component]:
    """Register the exact definition in each worker before capture.

    This is an explicit author contract: abstract output, facts, tensor axes,
    state, layout and OpTable placement still belong to the Component. It does
    not register subclasses or authorize changing the definition afterward.
    """
    if (not isinstance(kind, type) or not issubclass(kind, inn.Component)
            or not callable(kind.forward) or kind.forward is nn.Module.forward):
        raise TypeError("Capture registration requires a concrete Component class with forward()")
    previous = _REGISTERED.get(kind)
    if previous is not None and previous is not kind.forward:
        raise ValueError("A registered Component forward changed; define and register a new exact class")
    _REGISTERED[kind] = kind.forward
    return kind


def is_capture_component(module: nn.Module) -> bool:
    """Require exact-class registration and its unchanged forward definition."""
    if not isinstance(module, inn.Component):
        return False
    kind = type(module)
    return _REGISTERED.get(kind) is kind.forward


def is_builtin_capture_component(module: nn.Module) -> bool:
    return type(module) in _BUILTINS and is_capture_component(module)


__all__ = ["register_capture_component"]
