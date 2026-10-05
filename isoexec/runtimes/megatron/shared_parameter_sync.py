"""Megatron construction adapter for runtime-neutral canonical synchronization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from torch import nn

from isoexec.schema import ShardError
from isoexec.sync.parameter_sync import ParameterSync as CanonicalParameterSync
from .native_optimizer import MegatronOptimizerBinding, validation_resources
from .optimizer_copy import require_copy_agreement

if TYPE_CHECKING:
    from isoexec.model.v2.runtime import RuntimeStage


def install_parameter_sync(binding: CanonicalParameterSync, model: nn.Module, ddp: Any, optimizer: Any) -> None:
    """Attach/admit actual native storage; callback installation belongs to the host."""
    native = binding.binding
    if not isinstance(native, MegatronOptimizerBinding):
        raise ShardError("Megatron installation requires its native optimizer binding")
    native.attach(model, ddp, optimizer)
    binding.admit()


class ParameterSync(CanonicalParameterSync):
    """Preserve the native prepare/install surface while delegating semantics."""

    @classmethod
    def prepare(cls, runtime: RuntimeStage, binding: Any = None, *, pg_collection: Any = None) -> ParameterSync:
        # Positional compatibility: existing native callers provide their group
        # collection here; the canonical core instead receives a typed binding.
        groups = pg_collection if pg_collection is not None else binding
        group = cast(Any, runtime.prepared.placement.pp.group)
        validation, queries = validation_resources(runtime.prepared.placement, groups)
        errors = ([] if getattr(groups, "pp", group) is group
                  else ["Canonical ownership and native Megatron PP groups differ"])
        require_copy_agreement(errors, owner_groups=validation)
        return cast(ParameterSync, super().prepare(runtime, MegatronOptimizerBinding(
            group, validation_groups=validation, query_groups=queries)))

    def install(self, model: nn.Module, ddp: Any, optimizer: Any) -> None:
        install_parameter_sync(self, model, ddp, optimizer)


__all__ = ["ParameterSync", "MegatronOptimizerBinding", "install_parameter_sync"]
