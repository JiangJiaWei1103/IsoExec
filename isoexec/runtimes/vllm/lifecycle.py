"""Lifecycle facade; native versions and private fields belong to adapters."""

from __future__ import annotations

from typing import Any


def owner_collective_rpc(original: Any) -> Any:
    """Construct the explicitly selected 0.28 ABI for native-free fixtures."""
    from .residency_v028 import owner_collective_rpc as wrap

    return wrap(original)


def install() -> None:
    """Retain the general plugin entrypoint without exposing native internals."""
    from .residency_v028 import install as install_adapter

    install_adapter()


__all__ = ["install", "owner_collective_rpc"]
