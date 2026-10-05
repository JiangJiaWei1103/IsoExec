"""Runtime-neutral optimizer resources required by canonical synchronization."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import nn
from isoexec.checks.weights import _byte_chunks

NamedParameters = Sequence[tuple[str, nn.Parameter]]
OptimizerOptions = tuple[tuple[str, object], ...]


def same_model_image(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Require identical dtype/shape/bytes and preserve the existing NaN refusal."""
    return (left.shape == right.shape and left.dtype == right.dtype and left.device == right.device
            and torch.equal(left, right)
            and all(torch.equal(a, b) for a, b in zip(_byte_chunks(left, host=False),
                                                     _byte_chunks(right, host=False), strict=True)))


@dataclass(frozen=True)
class MasterImage:
    """Complete native master and its declared image in model storage."""

    value: torch.Tensor
    model_value: torch.Tensor


class NativeOptimizerBinding(Protocol):
    """Native-owned resources consumed by the canonical PP algorithm.

    ``gradient`` exposes the complete mutable contribution after native DP/TP
    finalization, never a reduce-scattered fragment. ``master_image`` resolves
    native shards and the qualified conversion into full local model storage.
    ``mark_replica`` assigns statistics ownership without preventing each copy
    from stepping. Finalization invokes the supplied native callback once.

    Installed resources may be temporarily offloaded: ``require_installed``
    preserves their owner identity, while ``require_ready`` checks executable
    gradient storage. ``refresh_storage`` is called only by an authorized
    residency transition after canonical value agreement has been checked.
    """

    @property
    def pipeline_group(self) -> Any: ...

    @property
    def validation_groups(self) -> tuple[Any, ...]:
        """Ordered runtime-owned error domains, independent of norm math."""
        ...

    @property
    def ready(self) -> bool: ...

    def mark_replica(self, parameter: nn.Parameter, *, owner: bool) -> None: ...
    def admission_errors(self, parameters: NamedParameters) -> tuple[str, ...]: ...
    def admit(self, parameters: NamedParameters) -> None: ...
    def invalidate(self) -> None: ...
    def require_installed(self) -> None: ...
    def require_ready(self) -> None: ...
    def gradient(self, parameter: nn.Parameter) -> torch.Tensor | None: ...
    def master_image(self, parameter: nn.Parameter, *, initial: bool) -> MasterImage: ...
    def optimizer_options(self, parameter: nn.Parameter) -> OptimizerOptions | None: ...
    def validate_query_order(self, parameters: NamedParameters) -> None:
        """Agree native collective query order before per-parameter queries."""
        ...
    def refresh_storage(self, parameters: NamedParameters) -> None: ...
    def verify_copyback(self, parameters: NamedParameters) -> None: ...
    def finalize_gradients(
        self,
        callback: Callable[..., Any],
        chunks: Sequence[Any],
        num_tokens: torch.Tensor | None,
        kwargs: Mapping[str, Any],
    ) -> Any: ...


__all__ = ["NativeOptimizerBinding", "MasterImage", "NamedParameters", "OptimizerOptions", "same_model_image"]
