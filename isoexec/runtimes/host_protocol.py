"""Structural access to logical models and borrowed weight streams without importing a runtime
host. Wrappers expose these protocols to weight export and synchronization callers.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from torch import Tensor, nn

    from isoexec.schema import Placement
    from isoexec.sync.weights import FullProvider
    from isoexec.sync.v2 import CanonicalTransfer


@runtime_checkable
class LogicalModelHost(Protocol):
    @property
    def logical_model(self) -> "nn.Module":
        """The logical model whose registered tensors the host executes."""
        ...


@runtime_checkable
class WeightEmissionHost(Protocol):
    def emitted_parameter_names(self) -> tuple[str, ...]:
        """Canonical parameters this physical host owns for emission."""
        ...


@runtime_checkable
class ExecutionReadyHost(Protocol):
    def require_execution_ready(self) -> None:
        """Reject native execution/replay while this owner's update is uncommitted."""
        ...


def weight_emission_host(model: object) -> WeightEmissionHost | None:
    """Find emission ownership before a framework wrapper loses the host API."""
    seen: set[int] = set()
    current = model
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, WeightEmissionHost):
            return current
        current = getattr(current, "module", None)
        if current is None:
            break
    return None


@runtime_checkable
class CanonicalWeightHost(Protocol):
    @property
    def canonical_weight_transfer(self) -> CanonicalTransfer:
        """Persistent canonical storage and its owner-controlled update port."""
        ...


def canonical_weight_host(model: object) -> CanonicalWeightHost | None:
    """Retain canonical ownership while traversing framework module wrappers."""
    seen: set[int] = set()
    current = model
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, CanonicalWeightHost):
            return current
        current = getattr(current, "module", None)
        if current is None:
            break
    return None


@runtime_checkable
class StorageWeightHost(LogicalModelHost, Protocol):
    @property
    def borrowed_weight_storage(self) -> bool:
        """Exported tensors borrow one transient storage group at a time."""
        ...

    def stream_weights(
        self,
        *,
        dst: Placement,
        synced_buffers: Iterable[str],
        full_provider: FullProvider | None = None,
    ) -> Iterator[tuple[str, Tensor]]:
        """Yield canonical tensors while their storage group remains resident."""
        ...


def logical_model(model):
    """Leave bare logical models and custom-table fixtures unchanged."""
    return model.logical_model if isinstance(model, LogicalModelHost) else model


__all__ = ["LogicalModelHost", "WeightEmissionHost", "ExecutionReadyHost", "CanonicalWeightHost", "StorageWeightHost", "logical_model",
           "weight_emission_host", "canonical_weight_host"]
