"""Local capture records. FX executes the program; these records describe it.

This is not a wire format. Workers receive JSON source/configuration fields and
capture locally; modules, callables, and GraphModules are never sent here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from torch import fx, nn
from torch.fx.node import Target

from isoexec.model.contract import ModelContract
from isoexec.nn.inspect import Inventory


class PipelineError(ValueError):
    """An actionable capture/mapping refusal, with fields for worker error reports."""

    def __init__(
        self, code: str, *, phase: str, model: str, location: str, reason: str,
        action: str, required_information: str = "none", context: Mapping[str, object] | None = None,
    ) -> None:
        self.code, self.phase, self.model = code, phase, model
        self.location, self.reason, self.action = location, reason, action
        self.required_information = required_information
        self.context = dict(context or {})
        super().__init__(
            f"[{code}] {reason}\nphase: {phase}\nmodel: {model}\nlocation: {location}\n"
            f"required_information: {required_information}\naction: {action}\ncontext: {self.context}"
        )

    def to_dict(self) -> dict[str, object]:
        """Expose diagnostic fields to adapters without serializing an exception object."""
        return {name: getattr(self, name) for name in (
            "code", "phase", "model", "location", "reason", "required_information", "action", "context",
        )}


@dataclass(frozen=True)
class ValueRef:
    name: str


@dataclass(frozen=True)
class ExecutionNode:
    name: str
    op: str
    target: Target
    args: tuple[object, ...]
    kwargs: dict[str, object]
    inputs: tuple[str, ...]
    calls: tuple[int, ...]
    source: str | None
    type_expr: type | str | None


@dataclass(frozen=True)
class ModuleCall:
    index: int
    path: str
    module_type: type[nn.Module]
    parent: int | None
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class LogicalLayer:
    index: int
    path: str
    call: int
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class ExecutionGraph:
    program: fx.GraphModule
    nodes: tuple[ExecutionNode, ...]
    calls: tuple[ModuleCall, ...]
    layers: tuple[LogicalLayer, ...]
    layer_source: str
    head: str
    inventory: Inventory
    contract: ModelContract
    state_nodes: dict[str, str]
    training_modes: tuple[tuple[str, bool], ...]
    execution_modes: tuple[bool, bool, tuple[tuple[str, bool, str], ...]]
