"""Global authored metadata, captured before stage pruning or placement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from torch import nn

from isoexec.checks.config import ConfigSnapshot, component_facts, config_snapshot
from isoexec.model.contract import ModelContract
from isoexec.nn.component import Component
from isoexec.nn.inspect import Inventory, executed_modules, inventory
from isoexec.state.contract import StateSpec

from .graph import ExecutionGraph, LogicalLayer
from .partition import StagePlan


@dataclass(frozen=True)
class ModelMetadata:
    inventory: Inventory
    contract: ModelContract
    layers: tuple[LogicalLayer, ...]
    config: ConfigSnapshot
    component_facts: Mapping[str, Mapping[str, Any]]
    declared_ops: Mapping[str, Mapping[str, str]]

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    def ops_for_stage(self, stage: StagePlan) -> Mapping[str, Mapping[str, str]]:
        """Declared slots only; resolved bindings and precision come from placement."""
        return MappingProxyType({
            path: slots for path, slots in self.declared_ops.items()
            if any(path == root or path.startswith(root + ".") for root in stage.module_paths)
        })

    def state_specs(self, stage: StagePlan | None = None) -> Mapping[str, tuple[StateSpec, ...]]:
        """Reuse contract entries under original component FQNs for native cache queries."""
        contract = self.contract if stage is None else stage.contract
        declarations = {decl.state_id: decl.specs for decl in contract.state_decls}
        return MappingProxyType({ref.module_path: declarations[ref.state_id] for ref in contract.state_refs})


def prepare_metadata(model: nn.Module, captured: ExecutionGraph) -> ModelMetadata:
    """Snapshot existing declarations; no native resources or V1 model schema are needed."""
    snapshot = config_snapshot(model)
    if inventory(model) != captured.inventory:
        raise ValueError("Global model inventory changed after capture; rebuild and capture before metadata preparation")
    for node in captured.program.graph.nodes:
        if node.op == "call_module" and not node.meta.get("isoexec_guard"):
            path = str(node.target)
            if model.get_submodule(path) is not captured.program.get_submodule(path):
                raise ValueError(f"{path}: metadata must describe the original captured component")
    declared = {
        path: MappingProxyType({slot: module.slots.op_of(slot) for slot in module.slots})
        for path, module in executed_modules(model) if isinstance(module, Component)
    }
    facts = {path: MappingProxyType(values) for path, values in component_facts(model).items()}
    return ModelMetadata(captured.inventory, captured.contract, captured.layers, snapshot,
                         MappingProxyType(facts), MappingProxyType(declared))


__all__ = ["ModelMetadata", "prepare_metadata"]
