"""Map native logical-layer ranges to executable stages and live boundary values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import operator
from typing import Any, Literal, cast

import torch
from torch import fx, nn

from isoexec.model.contract import ModelContract
from isoexec.nn.component import Component
from isoexec.nn.inspect import Inventory

from .graph import ExecutionGraph, PipelineError
from .gradient_domains import GradientContribution, gradient_liveness, replicated_gradient_contributions
from .head import HeadPrograms, split_head
from .ownership import CanonicalTensorOwnership, PlacementEmissionPlan, canonical_tensor_ownership, placement_emission_plan
from .values import ScalarRecipe, ValueSource, metadata_sources, scalar_recipe


@dataclass(frozen=True)
class BoundaryValue:
    name: str
    source: Literal["root", "activation"]
    kind: Literal["tensor", "scalar", "context", "unknown"]
    shape: tuple[int | str, ...] | None = None
    dtype: torch.dtype | None = None
    stride: tuple[int | str, ...] | None = None
    device: torch.device | None = None
    recipe: ScalarRecipe | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class TensorBinding:
    local_name: str
    canonical_name: str
    kind: Literal["parameter", "buffer"]
    synced: bool = False


@dataclass(frozen=True)
class StagePlan:
    index: int
    layers: tuple[int, ...]
    nodes: tuple[str, ...]
    inputs: tuple[BoundaryValue, ...]
    outputs: tuple[BoundaryValue, ...]
    tensors: tuple[TensorBinding, ...]
    contract: ModelContract
    module_paths: tuple[str, ...]
    # Consumer facts only: this does not choose a gradient or emission owner.
    cross_stage_parameters: tuple[tuple[str, tuple[int, ...]], ...] = ()
    # Global facts are carried on every stage, including nonconsumer PP ranks.
    canonical_ownership: tuple[CanonicalTensorOwnership, ...] = ()
    emission_plans: tuple[PlacementEmissionPlan, ...] = ()
    # TP-only gradient uses are global facts so PP cannot hide a conflicting use.
    tp_gradient_contributions: tuple[GradientContribution, ...] = ()
    # Full-program adjoints remain authoritative after PP extracts local graphs.
    gradient_live_nodes: frozenset[str] = frozenset()
    gradient_contract_errors: tuple[str, ...] = ()

    @property
    def tensor_ownership(self) -> tuple[PlacementEmissionPlan, ...]:
        """Compatibility view of deployment emission facts."""
        return self.emission_plans


@dataclass(frozen=True)
class PipelinePlan:
    assignments: tuple[tuple[int, int], ...]
    stages: tuple[StagePlan, ...]
    tensor_stages: Mapping[str, tuple[int, ...]]
    state_stages: Mapping[str, int]
    head_stage: int
    inventory: Inventory
    contract: ModelContract
    canonical_ownership: tuple[CanonicalTensorOwnership, ...] = ()
    emission_plans: tuple[PlacementEmissionPlan, ...] = ()


class StageModule(fx.GraphModule):
    plan: StagePlan

    def __init__(self, root: nn.Module, graph: fx.Graph, index: int, head_name: str | None) -> None:
        super().__init__(root, graph, class_name=f"PipelineStage{index}")
        self.training = root.training
        self.meta.update(getattr(root, "meta", {}))
        # The full-stage graph already owns these exact modules and parameters.
        # Keeping the alternate programs in a record avoids duplicate registration.
        self._head_programs: HeadPrograms | None = None if head_name is None else split_head(self, head_name)

    @property
    def head_inputs(self) -> tuple[str, ...]:
        return () if self._head_programs is None else self._head_programs.inputs

    @property
    def has_head_programs(self) -> bool:
        return self._head_programs is not None

    def _owns_program(self, program: nn.Module) -> bool:
        programs = self._head_programs
        return (program is self
                or (programs is not None and (program is programs.body or program is programs.head)))

    def _refresh_view(self, program: fx.GraphModule) -> fx.GraphModule:
        # Buffers and assign=True loads can replace held Tensor objects after extraction.
        for node in program.graph.nodes:
            if node.op not in ("get_attr", "call_module"):
                continue
            target = str(node.target)
            owner, _, name = target.rpartition(".")
            setattr(program.get_submodule(owner), name, getattr(self.get_submodule(owner), name))
        return program

    @property
    def body_program(self) -> fx.GraphModule:
        if self._head_programs is None:
            raise ValueError("Only the final stage has a separate body/head interface")
        return self._refresh_view(self._head_programs.body)

    @property
    def head_program(self) -> fx.GraphModule:
        if self._head_programs is None:
            raise ValueError("Only the final stage owns the terminal head")
        return self._refresh_view(self._head_programs.head)

    def forward_body(self, *args: Any) -> tuple[Any, ...]:
        return cast(tuple[Any, ...], self.body_program(*args))

    def compute_logits(self, *args: Any) -> torch.Tensor:
        return cast(torch.Tensor, self.head_program(*args))


class PartitionedModel(fx.GraphModule):
    plan: PipelinePlan

    def __init__(self, stages: Sequence[StageModule], graph: fx.Graph, plan: PipelinePlan) -> None:
        names = tuple(f"stage_{index}" for index in range(len(stages)))
        super().__init__(dict(zip(names, stages, strict=True)), graph, class_name="PartitionedModel")
        self.plan = plan
        self._stage_names = names

    @property
    def stages(self) -> tuple[StageModule, ...]:
        return tuple(cast(StageModule, self.get_submodule(name)) for name in self._stage_names)


def _error(captured: ExecutionGraph, reason: str, *, code: str = "PP_ASSIGNMENT_INVALID",
           location: str = "assignment", context: Mapping[str, object] | None = None) -> PipelineError:
    root = next((call for call in captured.calls if not call.path and call.parent is None), None)
    model_type = type(captured.program) if root is None else root.module_type
    return PipelineError(
        code, phase="partition", model=f"{model_type.__module__}.{model_type.__qualname__}", location=location, reason=reason,
        action=("Provide native-assigned, ordered half-open layer ranges covering every logical layer once."
                if code == "PP_ASSIGNMENT_INVALID" else
                "Use a partition with representable dependencies and local state ownership; "
                "resolve the named missing boundary capability before native execution."),
        context=context,
    )


def _assignments(captured: ExecutionGraph, assignments: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not isinstance(assignments, (tuple, list)) or not assignments:
        raise _error(captured, "Expected one ordered (start, stop) layer range per stage")
    result: list[tuple[int, int]] = []
    cursor, count = 0, len(captured.layers)
    for index, pair in enumerate(assignments):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise _error(captured, f"Stage {index} must specify (start, stop)")
        start, stop = pair
        if type(start) is not int or type(stop) is not int or start != cursor or not start <= stop <= count:
            raise _error(captured, f"Stage {index} range {pair!r} is not an ordered contiguous cover of {count} layers")
        result.append((start, stop))
        cursor = stop
    if cursor != count:
        raise _error(captured, f"Ranges cover {cursor} of {count} logical layers")
    return tuple(result)


def _node_owners(captured: ExecutionGraph, assignments: tuple[tuple[int, int], ...]) -> dict[fx.Node, int]:
    nodes = tuple(captured.program.graph.nodes)
    by_name = {node.name: node for node in nodes}
    order = {node: index for index, node in enumerate(nodes)}
    layer_stage = {layer: stage for stage, (start, stop) in enumerate(assignments) for layer in range(start, stop)}
    if not captured.layers:
        raise _error(captured, "Captured model has no logical layers")
    scopes = [tuple(by_name[name] for name in layer.nodes if by_name[name].op.startswith("call_"))
              for layer in captured.layers]
    scoped = {node: layer_stage[index] for index, scope in enumerate(scopes) for node in scope}
    first, last = order[scopes[0][0]], order[scopes[-1][-1]]
    owners: dict[fx.Node, int] = {}
    for node in nodes:
        if not node.op.startswith("call_"):
            continue
        if node.meta.get("isoexec_guard"):
            owners[node] = 0
        elif node in scoped:
            owners[node] = scoped[node]
        elif order[node] < first:
            owners[node] = 0
        elif order[node] > last:
            owners[node] = len(assignments) - 1
        else:
            # Inter-layer work remains with the preceding layer, in original order.
            previous = max(i for i, scope in enumerate(scopes) if order[scope[-1]] < order[node])
            owners[node] = layer_stage[previous]
    for node, stage in owners.items():
        for dependency in node.all_input_nodes:
            if dependency in owners and owners[dependency] > stage:
                raise _error(captured, f"{node.name} depends on later-stage value {dependency.name}",
                             code="PP_BOUNDARY_UNSUPPORTED", location=node.name)
    return owners


def _dim(value: int | torch.SymInt) -> int | str:
    return str(value) if isinstance(value, torch.SymInt) else value


def _value(node: fx.Node, sources: Mapping[Any, ValueSource]) -> BoundaryValue:
    source: Literal["root", "activation"] = "root" if node.op == "placeholder" else "activation"
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return BoundaryValue(node.name, source, "tensor", tuple(_dim(dim) for dim in value.shape), value.dtype,
                             tuple(_dim(dim) for dim in value.stride()), value.device)
    if isinstance(value, (int, float, bool, torch.SymInt, torch.SymFloat, torch.SymBool)):
        return BoundaryValue(node.name, source, "scalar",
                             recipe=None if source == "root" else scalar_recipe(node, sources))
    declared = node.meta.get("isoexec_input_type")
    if node.op == "placeholder":
        kind = "scalar" if declared in (int, float, bool, str, type(None)) else "context"
        return BoundaryValue(node.name, source, kind)
    return BoundaryValue(node.name, source, "unknown")


def _extract(selected: Sequence[fx.Node], inputs: Sequence[fx.Node],
             outputs: Sequence[fx.Node], *, final: bool) -> fx.Graph:
    graph = fx.Graph()
    env: dict[fx.Node, fx.Node] = {}
    for node in inputs:
        copied = graph.placeholder(node.name, type_expr=node.type)
        copied.meta.update(node.meta)
        env[node] = copied

    def resolve(node: fx.Node) -> fx.Node:
        if node not in env:
            if node.op != "get_attr":
                raise ValueError(f"Missing stage input for {node.name}")
            env[node] = graph.node_copy(node, resolve)
        return env[node]

    for node in selected:
        env[node] = graph.node_copy(node, resolve)
    result = tuple(resolve(node) for node in outputs)
    graph.output(result[0] if final else result)
    return graph


def _tensor_bindings(captured: ExecutionGraph, stage: StageModule) -> tuple[TensorBinding, ...]:
    canonical = {name: name for name in captured.inventory}
    for tie in captured.inventory.ties:
        canonical.update({name: tie.logical for name in tie.aliases})
    bindings: list[TensorBinding] = []
    for name, _ in stage.named_parameters(remove_duplicate=False):
        if name not in canonical:
            raise _error(captured, f"Stage parameter {name!r} has no global inventory identity",
                         code="PP_BOUNDARY_UNSUPPORTED", location=name)
        bindings.append(TensorBinding(name, canonical[name], "parameter"))
    for name, _ in stage.named_buffers(remove_duplicate=False):
        bindings.append(TensorBinding(name, name, "buffer", name in captured.inventory.buffers))
    return tuple(bindings)


def _state_contracts(captured: ExecutionGraph, owners: Mapping[fx.Node, int], count: int
                     ) -> tuple[tuple[ModelContract, ...], dict[str, int]]:
    by_name = {node.name: stage for node, stage in owners.items()}
    state_stages: dict[str, int] = {}
    ref_stages: dict[str, int] = {}
    for ref in captured.contract.state_refs:
        name = captured.state_nodes.get(ref.module_path)
        if name not in by_name:
            raise _error(captured, f"Stateful module {ref.module_path!r} has no staged invocation",
                         code="PP_BOUNDARY_UNSUPPORTED", location=ref.module_path)
        stage = by_name[cast(str, name)]
        if ref.state_id in state_stages and state_stages[ref.state_id] != stage:
            raise _error(captured, f"Persistent state {ref.state_id!r} is shared across stages",
                         code="PP_BOUNDARY_UNSUPPORTED", location=ref.module_path)
        state_stages[ref.state_id] = stage
        ref_stages[ref.module_path] = stage
    contracts = tuple(ModelContract(
        tuple(decl for decl in captured.contract.state_decls if state_stages.get(decl.state_id) == stage),
        tuple(ref for ref in captured.contract.state_refs if ref_stages[ref.module_path] == stage),
        {path: fact for path, fact in captured.contract.op_facts.items() if ref_stages.get(path) == stage},
    ) for stage in range(count))
    return contracts, state_stages


def partition(captured: ExecutionGraph, assignments: Sequence[tuple[int, int]]) -> PartitionedModel:
    """Extract stages for native-supplied half-open logical-layer ranges.

    Root inputs are re-bound by adapters; only computed live values form pipeline
    activation payloads. The returned composition is a local equivalence harness,
    not a native scheduler or communication implementation.
    """
    ranges = _assignments(captured, assignments)
    program = captured.program
    from .dataflow import annotate_dataflow

    annotate_dataflow(program)
    adjoints = gradient_liveness(program)
    tp_gradient_contributions = replicated_gradient_contributions(program, captured.inventory, adjoints.nodes)
    gradient_live_nodes = frozenset(node.name for node in adjoints.nodes)
    if any(isinstance(module, Component) and module.placed for module in program.modules()):
        raise _error(captured, "Partition before component placement and local parameter sharding",
                     code="PP_BOUNDARY_UNSUPPORTED")
    nodes = tuple(program.graph.nodes)
    roots = tuple(node for node in nodes if node.op == "placeholder")
    owners = _node_owners(captured, ranges)
    sources = metadata_sources(program)
    output = next(node for node in nodes if node.op == "output")
    returned = output.args[0]
    if not isinstance(returned, fx.Node) or returned not in owners:
        raise _error(captured, "Expected one computed terminal output", code="PP_BOUNDARY_UNSUPPORTED")
    last_use = {node: max((owners[user] for user in node.users if user in owners), default=stage)
                for node, stage in owners.items()}
    count = len(ranges)
    live = [tuple(node for node in nodes if node in owners and owners[node] <= stage < last_use[node])
            for stage in range(count - 1)]
    contracts, state_stages = _state_contracts(captured, owners, count)
    stages: list[StageModule] = []
    tensor_stages: dict[str, list[int]] = {name: [] for name in (*captured.inventory, *captured.inventory.buffers)}
    for index, (start, stop) in enumerate(ranges):
        selected = tuple(node for node in nodes if owners.get(node) == index)
        incoming = () if index == 0 else live[index - 1]
        outgoing = (returned,) if index == count - 1 else live[index]
        direct_roots = {dependency for node in selected for dependency in node.all_input_nodes
                        if dependency.op == "placeholder"}
        inputs = tuple(node for node in roots if node in direct_roots) + incoming
        graph = _extract(selected, inputs, outgoing, final=index == count - 1)
        graph.lint()
        reserved = {"plan", "head_inputs", "has_head_programs", "body_program", "head_program", "forward_body",
                    "compute_logits", "_head_programs", "_owns_program", "_refresh_view"}
        collisions = {str(node.target).split(".", 1)[0] for node in graph.nodes
                      if node.op in ("call_module", "get_attr")} & reserved
        if collisions:
            raise _error(captured, f"Stage module paths collide with reserved adapter attributes: {sorted(collisions)}; rename those modules",
                         code="PP_BOUNDARY_UNSUPPORTED", location=f"stage[{index}]")
        stage = StageModule(program, graph, index, captured.head if index == count - 1 else None)
        stage.meta["isoexec_metadata_sources"] = dict(sources)
        graph.lint()
        tensors = _tensor_bindings(captured, stage)
        for binding in tensors:
            if binding.kind == "parameter" or binding.synced:
                consumers = tensor_stages.setdefault(binding.canonical_name, [])
                if index not in consumers:
                    consumers.append(index)
        module_paths = tuple(str(node.target) for node in selected
                             if node.op == "call_module" and not node.meta.get("isoexec_guard"))
        try:
            stage.plan = StagePlan(index, tuple(range(start, stop)), tuple(node.name for node in selected),
                                   tuple(_value(node, sources) for node in inputs),
                                   tuple(_value(node, sources) for node in outgoing), tensors, contracts[index], module_paths)
        except ValueError as exc:
            raise _error(captured, str(exc), code="PP_BOUNDARY_UNSUPPORTED", location=f"stage[{index}]") from exc
        stages.append(stage)

    assembly = fx.Graph()
    values = {node.name: assembly.placeholder(node.name, type_expr=node.type) for node in roots}
    result: fx.Node | None = None
    for index, stage in enumerate(stages):
        result = assembly.call_module(f"stage_{index}", tuple(values[value.name] for value in stage.plan.inputs))
        if index < count - 1:
            for offset, value in enumerate(stage.plan.outputs):
                values[value.name] = assembly.call_function(operator.getitem, (result, offset))
    assembly.output(result)
    plan = PipelinePlan(ranges, tuple(stage.plan for stage in stages),
                        {name: tuple(consumers) for name, consumers in tensor_stages.items()}, state_stages, count - 1, captured.inventory, captured.contract)
    logical = canonical_tensor_ownership(plan.inventory)
    emission = placement_emission_plan(logical, plan.tensor_stages, plan.stages)
    for stage in stages:
        cross_stage = tuple(sorted((name, consumers) for name, consumers in plan.tensor_stages.items()
                                   if name in plan.inventory.tensors and len(consumers) > 1
                                   and stage.plan.index in consumers))
        stage.plan = replace(stage.plan, cross_stage_parameters=cross_stage,
                             canonical_ownership=logical, emission_plans=emission,
                             tp_gradient_contributions=tp_gradient_contributions,
                             gradient_live_nodes=gradient_live_nodes,
                             gradient_contract_errors=adjoints.errors)
    plan = replace(plan, stages=tuple(stage.plan for stage in stages),
                   canonical_ownership=logical, emission_plans=emission)
    result_model = PartitionedModel(stages, assembly, plan)
    result_model.training = program.training
    for key, hook in program._forward_pre_hooks.items():
        result_model.register_forward_pre_hook(hook, with_kwargs=key in program._forward_pre_hooks_with_kwargs)
    return result_model


__all__ = ["BoundaryValue", "TensorBinding", "StagePlan", "PipelinePlan", "StageModule", "PartitionedModel", "partition"]
