"""Megatron construction adapter for runtime-neutral canonical synchronization."""

from __future__ import annotations

from typing import Any

from torch import nn

from isoexec.schema import ShardError
from isoexec.sync.parameter_sync import ParameterSync as CanonicalParameterSync
from .native_optimizer import MegatronOptimizerBinding


def install_parameter_sync(binding: CanonicalParameterSync, model: nn.Module, ddp: Any, optimizer: Any) -> None:
    """Attach/admit actual native storage; callback installation belongs to the host."""
    native = binding.binding
    if not isinstance(native, MegatronOptimizerBinding):
        raise ShardError("Megatron installation requires its native optimizer binding")
    native.attach(model, ddp, optimizer)
    binding.admit()


__all__ = ["MegatronOptimizerBinding", "install_parameter_sync"]
