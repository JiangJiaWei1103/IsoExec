"""Map native logical-layer ranges to executable stages and live boundary values."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

import torch
from torch import fx, nn

from isoexec.model.contract import ModelContract
from isoexec.nn.component import Component
from isoexec.nn.embed import Embedding
from isoexec.nn.head import LMHead

from .gradient_domains import GradientContribution, gradient_liveness, replicated_gradient_contributions
from .graph import ExecutionGraph, PipelineError, get_callable_nodes
from .head import HeadPrograms, split_head
from .outputs import model_outputs
from .ownership import PlacementEmissionPlan, canonical_tensor_ownership, placement_emission_plan
from .values import ScalarRecipe, ValueSource, metadata_sources, scalar_recipe


@dataclass(frozen=True)
class StageDefinition:
    """Describe a local stage for native pipeline-parallel construction.

    The ``module`` reuses upstream submodules and registered tensors. All its
    attributes (e.g., graph, submodules, parameters, buffers) must be treated
    as read-only and immutable during lowering.

    Attributes:
        module: FX graph module defining the local computation.
        pp_shared_parameter: qualified name of the local parameter involved in
            a cross-PP embedding/head tie; None if the stage has no such tie.
        remote_parameters: global parameter names that only other PP stages
            register.
        parameter_aliases: global parameter names this stage registers under
            another local name, e.g., ``embed.weight`` to a final stage's
            ``head.weight``.
    """

    module: fx.GraphModule
    pp_shared_parameter: str | None
    # TODO(jiangjiawei1103): After MoE support, review PP weight-name ownership.
    # Remove these fields and their native-model copies once loading/update boundaries
    # supply this infor, preserving unknown-name rejection and cross-PP tied-weight loading.
    remote_parameters: frozenset[str] = frozenset()
    parameter_aliases: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BoundaryValue:
    name: str
    source: Literal["root", "activation"]
    kind: Literal["tensor", "scalar", "context", "unknown"]
    shape: tuple[int | str, ...] | None = None
    dtype: torch.dtype | None = None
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
    inputs: tuple[BoundaryValue, ...]
    outputs: tuple[BoundaryValue, ...]
    tensors: tuple[TensorBinding, ...]
    contract: ModelContract
    module_paths: tuple[str, ...]
    aux_outputs: tuple[tuple[str, str], ...] = ()
    # Consumer facts only: this does not choose a gradient or emission owner.
    cross_stage_parameters: tuple[tuple[str, tuple[int, ...]], ...] = ()
    emission_plans: tuple[PlacementEmissionPlan, ...] = ()
    # TP-only gradient uses are global facts so PP cannot hide a conflicting use.
    tp_gradient_contributions: tuple[GradientContribution, ...] = ()
    # Full-program adjoints remain authoritative after PP extracts local graphs.
    gradient_live_nodes: frozenset[str] = frozenset()
    gradient_contract_errors: tuple[str, ...] = ()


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


def _validate_pp_ranges(captured: ExecutionGraph, assignments: Sequence[tuple[int, int]], *,
                        allow_empty: bool = False) -> tuple[tuple[int, int], ...]:
    """Validate PP layer ranges and return a contiguous cover of all logical layers."""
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
        if start == stop and not allow_empty:
            # TODO(jiangjiawei1103): Remove allow_empty during code cleanup.
            raise _error(captured, f"Stage {index} must contain at least one logical layer")
        result.append((start, stop))
        cursor = stop
    if cursor != count:
        raise _error(captured, f"Ranges cover {cursor} of {count} logical layers")
    return tuple(result)


def _map_callable_nodes_to_pp_ranks(captured: ExecutionGraph, assignments: tuple[tuple[int, int], ...]) -> dict[fx.Node, int]:
    nodes = tuple(captured.program.graph.nodes)
    callable_nodes = get_callable_nodes(nodes)
    by_name = {node.name: node for node in nodes}
    order = {node: index for index, node in enumerate(nodes)}
    layer_stage = {layer: stage for stage, (start, stop) in enumerate(assignments) for layer in range(start, stop)}
    if not captured.layers:
        raise _error(captured, "Captured model has no logical layers")
    scopes = [get_callable_nodes(by_name[name] for name in layer.nodes)
              for layer in captured.layers]
    scoped = {node: layer_stage[index] for index, scope in enumerate(scopes) for node in scope}
    first, last = order[scopes[0][0]], order[scopes[-1][-1]]
    owners: dict[fx.Node, int] = {}
    for node in callable_nodes:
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


def _get_nodes_crossing_pp_cut(
    callable_nodes: Sequence[fx.Node],
    pp_rank_by_callable_node: Mapping[fx.Node, int],
    *,
    after_pp_rank: int,
) -> tuple[fx.Node, ...]:
    """Return nodes computed before the PP cut and consumed after it.

    A node computed at PP rank <= ``after_pp_rank`` and used at PP rank
    > ``after_pp_rank`` crosses the cut; its value must be passed across it.
    """
    crossing_nodes = []
    # Iterate over all callable nodes since a value may cross a stage that doesn't use it.
    for node in callable_nodes:
        if pp_rank_by_callable_node[node] > after_pp_rank:
            continue
        for user in node.users:
            # The output node has no PP rank; handle None PP rank below.
            user_pp_rank = pp_rank_by_callable_node.get(user)
            if user_pp_rank is not None and user_pp_rank > after_pp_rank:
                crossing_nodes.append(node)
                break
    return tuple(crossing_nodes)


def _dim(value: int | torch.SymInt) -> int | str:
    return str(value) if isinstance(value, torch.SymInt) else value


def _value(node: fx.Node, sources: Mapping[Any, ValueSource]) -> BoundaryValue:
    source: Literal["root", "activation"] = "root" if node.op == "placeholder" else "activation"
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return BoundaryValue(
            name=node.name,
            source=source,
            kind="tensor",
            shape=tuple(_dim(dim) for dim in value.shape),
            dtype=value.dtype,
            device=value.device,
        )
    if isinstance(value, (int, float, bool, torch.SymInt, torch.SymFloat, torch.SymBool)):
        return BoundaryValue(
            name=node.name,
            source=source,
            kind="scalar",
            recipe=None if source == "root" else scalar_recipe(node, sources),
        )
    declared = node.meta.get("isoexec_input_type")
    if node.op == "placeholder":
        kind = "scalar" if declared in (int, float, bool, str, type(None)) else "context"
        return BoundaryValue(name=node.name, source=source, kind=kind)
    return BoundaryValue(name=node.name, source=source, kind="unknown")


def _build_local_graph(
    selected: Sequence[fx.Node],
    inputs: Sequence[fx.Node],
    outputs: Sequence[fx.Node],
    *,
    final: bool,
    aux: Mapping[str, fx.Node] | None = None,
) -> fx.Graph:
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
    primary = result[0] if final else result
    graph.output((primary, {name: resolve(node) for name, node in aux.items()}) if aux else primary)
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


def _validate_state_sharing(captured: ExecutionGraph) -> None:
    """Reject multiple StateRefs for the same state ID."""
    seen_state_ids = set()
    for ref in captured.contract.state_refs:
        if ref.state_id in seen_state_ids:
            raise _error(captured, f"Persistent state {ref.state_id!r} has multiple StateRefs; state sharing is unsupported",
                         code="PP_BOUNDARY_UNSUPPORTED", location=ref.module_path)
        seen_state_ids.add(ref.state_id)


def _state_contracts(captured: ExecutionGraph, owners: Mapping[fx.Node, int], count: int
                     ) -> tuple[ModelContract, ...]:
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
    return contracts


def _pp_shared_parameter(
    captured: ExecutionGraph,
    pp_rank_by_callable_node: Mapping[fx.Node, int],
    world_size: int,
    pp_rank: int,
) -> str | None:
    """Find this stage's qualified name for shared parameter.

    Support only cross-PP embed/head tie now. Sharing confined to one stage
    needs no cross-PP name.
    """
    gm = captured.program
    nodes = gm.graph.nodes
    head = next(node for node in nodes if node.name == captured.head)
    head_module = gm.get_submodule(str(head.target)) if head.op == "call_module" else None
    head_weight = id(head_module.weight) if isinstance(head_module, LMHead) else None

    param_refs_by_id = defaultdict(dict)
    embeds: dict[int, str] = {}
    # Current embed/head ties use call_module; skip get_attr parameter uses.
    for node in nodes:
        if node.op != "call_module":
            continue

        module = gm.get_submodule(str(node.target))
        node_pp_rank = pp_rank_by_callable_node[node]
        for name, parameter in module.named_parameters(remove_duplicate=False):
            param_refs = param_refs_by_id[id(parameter)]
            if node_pp_rank not in param_refs:
                param_refs[node_pp_rank] = f"{node.target}.{name}"
        if node_pp_rank == 0 and isinstance(module, Embedding) and id(module.weight) not in embeds:
            embeds[id(module.weight)] = f"{node.target}.weight"
    shared = None
    for param_id, refs in param_refs_by_id.items():
        if len(refs) == 1:
            # Embed/head tie within the same stage doesn't need cross-PP sharing.
            continue

        if param_id != head_weight or param_id not in embeds or set(refs) != {0, world_size - 1}:
            param_name = next(iter(refs.values()))
            raise _error(captured, f"Parameter {param_name!r} is shared across stages {tuple(refs)}; "
                         "only the first/last embedding and LMHead tie is supported",
                         code="PP_BOUNDARY_UNSUPPORTED", location=param_name)
        if pp_rank == 0:
            shared = embeds[param_id]
        elif pp_rank == world_size - 1:
            shared = f"{head.target}.weight"
    return shared


def define_stage(
    captured: ExecutionGraph,
    assignments: Sequence[tuple[int, int]],
    *,
    pp_rank: int,
) -> StageDefinition:
    """Define the requested PP stage with local inputs and outputs.

    Referenced submodules and registered tensors retain their identities and
    global names. Returned module must be treated as read-only and immutable
    during lowering.

    Args:
        captured: Unplaced captured computation.
        assignments: Half-open logical-layer ranges, one per PP rank.
        pp_rank: PP rank index.

    Returns:
        A stage definition whose module returns ``LMHead`` logits on the final
        stage, or an ordered tuple of values needed by later stages. With local
        auxiliary outputs, it returns ``(logits, aux)`` on the final stage or
        ``(outputs, aux)`` otherwise. Auxiliary values cross stages only if a
        later stage consumes them.
    """
    pp_ranges = _validate_pp_ranges(captured, assignments)
    if type(pp_rank) is not int or not 0 <= pp_rank < len(pp_ranges):
        raise _error(captured, f"pp_rank={pp_rank!r} is outside the {len(pp_ranges)} PP stages")
    _validate_state_sharing(captured)

    src_gm = captured.program
    src_gm.graph.lint()
    if any(isinstance(module, Component) and module.placed for module in src_gm.modules()):
        raise _error(captured, "Partition before component placement and local parameter sharding",
                     code="PP_BOUNDARY_UNSUPPORTED")
    nodes = tuple(src_gm.graph.nodes)
    callable_nodes = get_callable_nodes(nodes)
    pp_rank_by_callable_node = _map_callable_nodes_to_pp_ranks(captured, pp_ranges)

    output = next(node for node in nodes if node.op == "output")
    returned, aux = model_outputs(output.args[0])
    if not isinstance(returned, fx.Node) or returned not in callable_nodes:
        raise _error(captured, "Expected one computed terminal output", code="PP_BOUNDARY_UNSUPPORTED")
    if any(node not in callable_nodes for node in aux.values()):
        raise _error(captured, "Auxiliary outputs must be produced by captured operations",
                     code="PP_BOUNDARY_UNSUPPORTED")

    if len(pp_ranges) == 1:
        # TODO(jiangjiawei1103): Remove recompile if we make sure graph isn't edited.
        src_gm.recompile()
        return StageDefinition(src_gm, None)

    local_nodes = tuple(node for node in nodes if pp_rank_by_callable_node.get(node) == pp_rank)
    local_roots = {
        input_node
        for node in local_nodes
        for input_node in node.all_input_nodes
        # Source placeholders represent forward function inputs.
        if input_node.op == "placeholder"
    }
    # _build_local_graph creates placeholders by inputs order so we preserve positional
    # arg order for local forward.
    inputs = tuple(node for node in nodes if node in local_roots)
    if pp_rank != 0:
        inputs += _get_nodes_crossing_pp_cut(
            callable_nodes, pp_rank_by_callable_node, after_pp_rank=pp_rank - 1,
        )
    final_stage = pp_rank == len(pp_ranges) - 1
    if final_stage:
        outputs = (returned,)
    else:
        outputs = _get_nodes_crossing_pp_cut(
            callable_nodes, pp_rank_by_callable_node, after_pp_rank=pp_rank,
        )
    local_aux = {name: node for name, node in aux.items() if node in local_nodes}
    shared = _pp_shared_parameter(captured, pp_rank_by_callable_node, len(pp_ranges), pp_rank)
    graph = _build_local_graph(local_nodes, inputs, outputs, final=final_stage, aux=local_aux)
    stage_gm = fx.GraphModule(src_gm, graph)

    # PyTorch 2.11 re-registers get_attr buffers as persistent.
    # https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/fx/graph_module.py#L252-L256
    # TODO(jiangjiawei1103): Remove this restoration after upgrading to PyTorch with the _copy_attr persistence fix.
    for node in graph.nodes:
        if node.op == "get_attr":
            parent, _, name = str(node.target).rpartition(".")
            if name in src_gm.get_submodule(parent)._non_persistent_buffers_set:
                stage_gm.get_submodule(parent)._non_persistent_buffers_set.add(name)

    graph.lint()
    remote, aliases = _stage_parameter_names(src_gm, stage_gm)
    return StageDefinition(stage_gm, shared, remote, aliases)


def _stage_parameter_names(source: fx.GraphModule, stage: fx.GraphModule) -> tuple[frozenset[str], dict[str, str]]:
    """Name source Parameters that ``stage`` registers under another name, and those other stages own.

    ``stage`` shares Parameter identity with ``source``.
    """
    local = dict(stage.named_parameters(remove_duplicate=False))
    owners: dict[nn.Parameter, str] = {}
    for name, parameter in local.items():
        owners.setdefault(parameter, name)
    remote, aliases = set(), {}
    for name, parameter in source.named_parameters(remove_duplicate=False):
        if name in local:
            continue
        if parameter in owners:
            aliases[name] = owners[parameter]
        else:
            remote.add(name)
    return frozenset(remote), aliases


def partition(captured: ExecutionGraph, assignments: Sequence[tuple[int, int]]) -> tuple[StageModule, ...]:
    """Extract stages for native-supplied half-open logical-layer ranges.

    Root inputs are re-bound by adapters; only computed live values form pipeline
    activation payloads. Native schedulers own stage selection and communication.
    """
    # Preserve the legacy partition API's empty-stage behavior until cleanup.
    ranges = _validate_pp_ranges(captured, assignments, allow_empty=True)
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
    owners = _map_callable_nodes_to_pp_ranks(captured, ranges)
    sources = metadata_sources(program)
    output = next(node for node in nodes if node.op == "output")
    returned, aux = model_outputs(output.args[0])
    if any(node not in owners for node in aux.values()):
        raise _error(captured, "Auxiliary outputs must be produced by captured operations",
                     code="PP_BOUNDARY_UNSUPPORTED")
    if not isinstance(returned, fx.Node) or returned not in owners:
        raise _error(captured, "Expected one computed terminal output", code="PP_BOUNDARY_UNSUPPORTED")
    last_use = {node: max((owners[user] for user in node.users if user in owners), default=stage)
                for node, stage in owners.items()}
    count = len(ranges)
    live = [tuple(node for node in nodes if node in owners and owners[node] <= stage < last_use[node])
            for stage in range(count - 1)]
    contracts = _state_contracts(captured, owners, count)
    stages: list[StageModule] = []
    tensor_stages: dict[str, list[int]] = {name: [] for name in (*captured.inventory, *captured.inventory.buffers)}
    for index, (start, stop) in enumerate(ranges):
        selected = tuple(node for node in nodes if owners.get(node) == index)
        incoming = () if index == 0 else live[index - 1]
        outgoing = (returned,) if index == count - 1 else live[index]
        direct_roots = {dependency for node in selected for dependency in node.all_input_nodes
                        if dependency.op == "placeholder"}
        inputs = tuple(node for node in roots if node in direct_roots) + incoming
        local_aux = {name: node for name, node in aux.items() if owners.get(node) == index}
        graph = _build_local_graph(selected, inputs, outgoing, final=index == count - 1, aux=local_aux)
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
            stage.plan = StagePlan(
                index=index,
                layers=tuple(range(start, stop)),
                inputs=tuple(_value(node, sources) for node in inputs),
                outputs=tuple(_value(node, sources) for node in outgoing),
                tensors=tensors,
                contract=contracts[index],
                module_paths=module_paths,
                aux_outputs=tuple((name, node.name) for name, node in local_aux.items()),
            )
        except ValueError as exc:
            raise _error(captured, str(exc), code="PP_BOUNDARY_UNSUPPORTED", location=f"stage[{index}]") from exc
        stages.append(stage)

    consumer_stages = {name: tuple(consumers) for name, consumers in tensor_stages.items()}
    stage_plans = tuple(stage.plan for stage in stages)
    logical = canonical_tensor_ownership(captured.inventory)
    emission = placement_emission_plan(logical, consumer_stages, stage_plans)
    for stage in stages:
        cross_stage = tuple(sorted((name, consumers) for name, consumers in consumer_stages.items()
                                   if name in captured.inventory.tensors and len(consumers) > 1
                                   and stage.plan.index in consumers))
        stage.plan = replace(stage.plan, cross_stage_parameters=cross_stage,
                             emission_plans=emission,
                             tp_gradient_contributions=tp_gradient_contributions,
                             gradient_live_nodes=gradient_live_nodes,
                             gradient_contract_errors=adjoints.errors)
    return tuple(stages)


__all__ = ["BoundaryValue", "StageDefinition", "StageModule", "StagePlan", "TensorBinding", "define_stage", "partition"]
