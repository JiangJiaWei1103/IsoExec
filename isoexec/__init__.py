"""Exact trainer and rollout execution, with explicit host installation.

Importing IsoExec initializes no CUDA context and imports no serving framework.
"""
from __future__ import annotations

from importlib import import_module

__version__ = "0.1.0"
__all__ = ["build", "register", "weights", "load", "names", "handshake", "check", "IsoExecConfig"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(".config" if name == "IsoExecConfig" else ".api", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
