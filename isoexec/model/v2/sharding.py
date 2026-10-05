"""Build shard plans from component ownership and canonical stage tensor bindings."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import cast

import torch
from torch import nn

from isoexec.nn import Component
from isoexec.nn.inspect import HELD_DTYPES, Inventory
from isoexec.runtimes.parallel import LocalSpec, PlanFacts
from isoexec.schema import Placement, ShardAxis, ShardError, TensorPlanMetadata

from .partition import TensorBinding


def tensor_plan_facts(model: nn.Module, inventory: Inventory) -> PlanFacts:
    """Read global shapes and ownership before placement, stage cutting or EP pruning."""
    table = {**inventory.tensors, **inventory.buffers}
    canonical = {name: name for name in table}
    for tie in inventory.ties:
        canonical.update({alias: tie.logical for alias in tie.aliases})
    metadata: dict[str, TensorPlanMetadata] = {}
    identities: dict[str, int] = {}
    reached: set[str] = set()

    def record(name: str, tensor: torch.Tensor, axis: ShardAxis, facts: TensorPlanMetadata) -> None:
        if not isinstance(facts, TensorPlanMetadata):
            raise ShardError(f"{name}: tensor_plan_metadata() must return TensorPlanMetadata values")
        expert_fields = (facts.expert_id, facts.num_experts, facts.expert_axis)
        if axis.kind == "expert" and any(field is None for field in expert_fields):
            raise ShardError(f"{name}: expert tensor needs an explicit global id/count and ETP axis")
        if axis.kind != "expert" and any(field is not None for field in expert_fields):
            raise ShardError(f"{name}: expert planning metadata requires an expert shard axis")
        owner = canonical.get(name)
        if owner is None:
            raise ShardError(f"{name}: tensor has no global inventory identity")
        logical = table[owner]
        if logical.shard != axis:
            raise ShardError(f"{name}: shard axis disagrees with canonical tensor {owner}")
        if tuple(tensor.shape) != tuple(logical.shape) or HELD_DTYPES.get(tensor.dtype) != logical.dtype:
            raise ShardError(f"{name}: held shape/dtype disagrees with global tensor {owner}")
        if identities.setdefault(owner, id(tensor)) != id(tensor):
            raise ShardError(f"{name}: declared alias of {owner} is not the same tensor")
        if metadata.setdefault(owner, facts) != facts:
            raise ShardError(f"{name}: tied tensor {owner} has incompatible component ownership")
        reached.add(name)

    for path, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, Component) and module.placed:
            raise ShardError(f"{path}: collect global tensor facts before placement")
        validate = getattr(module, "validate_tensor_plan", None)
        if callable(validate):
            cast(Callable[[], None], validate)()
        declarations = getattr(module, "tensor_axes", None)
        axes = cast(Callable[[], Mapping[str, ShardAxis]], declarations)() if callable(declarations) else {}
        parameters = {role: tensor for role, tensor in module._parameters.items() if tensor is not None}
        if set(parameters) != set(axes):
            raise ShardError(f"{path or '<root>'}: tensor_axes() must declare every direct parameter exactly once")
        declarations = getattr(module, "synced_buffers", None)
        buffers = cast(Callable[[], Mapping[str, ShardAxis]], declarations)() if callable(declarations) else {}
        facts_method = getattr(module, "tensor_plan_metadata", None)
        facts_by_role = (cast(Callable[[], Mapping[str, TensorPlanMetadata]], facts_method)()
                         if callable(facts_method) else
                         {role: TensorPlanMetadata() for role in (*parameters, *buffers)})
        expected = set(parameters) | set(buffers)
        if set(facts_by_role) != expected:
            raise ShardError(f"{path or '<root>'}: tensor_plan_metadata() must declare each direct parameter "
                             "and synced buffer exactly once")
        for role, tensor in parameters.items():
            record(f"{path}.{role}" if path else role, tensor, axes[role], facts_by_role[role])
        for role, axis in buffers.items():
            tensor = module._buffers.get(role)
            if tensor is None:
                raise ShardError(f"{path}.{role}: declared synced buffer is absent")
            record(f"{path}.{role}" if path else role, tensor, axis, facts_by_role[role])
    missing = set(canonical) - reached
    if missing:
        raise ShardError(f"Global inventory contains tensors absent from the model: {sorted(missing)[:4]}")
    return PlanFacts(table, {}, {}, metadata)


def stage_tensor_plan(facts: PlanFacts, bindings: Sequence[TensorBinding],
                      placement: Placement) -> dict[str, LocalSpec]:
    """Plan a stage's canonical parameters and synced buffers at its native placement."""
    names = {binding.canonical_name for binding in bindings if binding.kind == "parameter" or binding.synced}
    missing = names - set(facts.table)
    if missing:
        raise ShardError(f"Stage tensors have no global inventory entries: {sorted(missing)[:4]}")
    missing = names - set(facts.tensor_metadata)
    if missing:
        raise ShardError(f"Stage tensors have no explicit component metadata: {sorted(missing)[:4]}")
    return PlanFacts({name: tensor for name, tensor in facts.table.items() if name in names}, {}, {},
                     {name: facts.tensor_metadata[name] for name in names}).plan(placement)


__all__ = ["tensor_plan_facts", "stage_tensor_plan"]
