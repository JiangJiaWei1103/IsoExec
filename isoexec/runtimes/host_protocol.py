"""Structural access to logical models and borrowed weight streams without importing a runtime
host. Wrappers expose these protocols to weight export and synchronization callers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from torch import nn


@runtime_checkable
class LogicalModelHost(Protocol):
    @property
    def logical_model(self) -> "nn.Module":
        """The logical model whose registered tensors the host executes."""
        ...


@runtime_checkable
class StorageWeightHost(LogicalModelHost, Protocol):
    @property
    def borrowed_weight_storage(self) -> bool:
        """Exported tensors borrow one transient storage group at a time."""
        ...

    def stream_weights(self, *, dst, synced_buffers, full_provider=None):
        """Yield canonical tensors while their storage group remains resident."""
        ...


def logical_model(model):
    """Leave bare logical models and custom-table fixtures unchanged."""
    return model.logical_model if isinstance(model, LogicalModelHost) else model


__all__ = ["LogicalModelHost", "StorageWeightHost", "logical_model"]
