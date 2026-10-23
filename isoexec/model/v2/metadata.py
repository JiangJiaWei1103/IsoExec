"""Global authored metadata, captured before stage pruning or placement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from torch import nn

from isoexec.checks.config import ConfigSnapshot, component_facts, config_snapshot
from isoexec.model.contract import ModelContract
from isoexec.nn.inspect import Inventory, inventory

from .graph import ExecutionGraph, LogicalLayer


@dataclass(frozen=True)
class ModelMetadata:
    inventory: Inventory
    contract: ModelContract
    layers: tuple[LogicalLayer, ...]
    config: ConfigSnapshot
    component_facts: Mapping[str, Mapping[str, Any]]

    @property
    def layer_count(self) -> int:
        return len(self.layers)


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
    facts = {path: MappingProxyType(values) for path, values in component_facts(model).items()}
    return ModelMetadata(captured.inventory, captured.contract, captured.layers, snapshot, MappingProxyType(facts))


__all__ = ["ModelMetadata", "prepare_metadata"]
