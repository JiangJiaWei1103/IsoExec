"""What a runtime wrapper may ask of a host WITHOUT importing the host package.

Three hosts wrap the logical model -- the Megatron stage module, and the two storage hosts under
``fsdp/`` and ``fsdp2/`` -- and two callers reach past the wrapper to the model inside it:
``api.weights()`` and the verl weight bridge. Neither may import a host to do it (``api.py`` would
then import megatron-core to answer a question about an FSDP model), so the two things they need are
stated here as structural protocols and nowhere else.

It sits in ``runtimes/`` and not beside the model because it is about HOSTS. It stood in ``common/``
while that package held the model class, and it named that class in a type annotation; the model is
an ``isoexec.nn`` tree now and the annotation is ``torch.nn.Module``, which is what these protocols
always meant -- neither of them reads anything model-shaped, only ``.logical_model``.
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
