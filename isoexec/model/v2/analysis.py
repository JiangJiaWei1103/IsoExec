"""Read-only layout and gradient analysis producing an immutable rewrite plan."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import torch
from torch import fx

from isoexec.nn.component import Component
from isoexec.nn.head import LMHead
from isoexec.schema import ShardError
from isoexec.schema.token_layout import TokenLayoutEffect

from .dataflow import tensor_nodes, tensor_shape, token_contract
from .export_normalize import _checked_output
from .gradient_domains import GradientContribution, GradientDomain, gradient_inputs
from .layout_rules import FunctionalAction, RESHAPE_OPS, functional_effect
from .prepare import PreparedStage
from .values import ScalarRecipe, ValueSource, scalar_recipe


class RewriteAction(Enum):
    COPY = "copy"
    COMPONENT = "component"
    CHECK_OUTPUT = "check_output"
    METADATA = "metadata"
    POINTWISE = "pointwise"
    RESHAPE = "reshape"


@dataclass(frozen=True)
class BoundaryCheck:
    token_axis: int | None = None
    token_factor: int = 1
    feature_width: int | None = None
    canonical_strides: bool = False


@dataclass(frozen=True)
class NodePlan:
    name: str
    action: RewriteAction
    sequence_sharded: bool
    scatter_inputs: tuple[str, ...] = ()
    scatter_output: bool = False
    tensor_inputs: tuple[str, ...] = ()
    keyword_overrides: tuple[tuple[str, Any], ...] = ()
    check: BoundaryCheck | None = None
    component_node: str | None = None
    recipe: ScalarRecipe | None = None
    metadata_roots: tuple[str, ...] = ()
    reshape_source: str | None = None
    metadata_name: str | None = None


@dataclass(frozen=True)
class LoweringPlan:
    nodes: tuple[NodePlan, ...]
    extra_roots: tuple[str, ...]
    head_node: str | None
    scatter_name: str | None
    gather_name: str | None
    external_gather: bool
    tp_gradient_parameters: frozenset[str]


def _scalar_as_data(node: fx.Node, seen: set[fx.Node] | None = None) -> bool:
    seen = set() if seen is None else seen
    if node in seen:
        return False
    seen.add(node)
    for user in node.users:
        if user.meta.get("isoexec_validation") or user.target in RESHAPE_OPS or user.target is torch.ops.aten._assert_scalar.default:
            continue
        if tensor_shape(user) is not None or user.op == "call_module" or _scalar_as_data(user, seen):
            return True
    return False


def _validate_gradient_contributions(contributions: list[GradientContribution]) -> None:
    by_parameter: dict[str, dict[bool, list[str]]] = {}
    for use in contributions:
        choices = by_parameter.setdefault(use.canonical, {})
        choices.setdefault(use.partial, []).append(f"{use.domain.value}: {use.local_name} at {use.node}")
        if len(choices) > 1:
            # Native finalization reduces one accumulated Parameter gradient,
            # so authored use domains cannot select conflicting policies.
            raise ShardError(
                f"{use.canonical}: shared parameter has mixed partial and complete gradient paths; uses={choices}. "
                "Use separate parameters or an existing component with an explicit gradient-ownership contract"
            )


def _token_dimension(node: fx.Node) -> Any:
    shape = tensor_shape(node)
    axis = node.meta.get("isoexec_context_token_axis")
    if axis is None and node.meta.get("isoexec_sequence_stream", False):
        axis = 0
    return shape[axis] if shape and type(axis) is int and 0 <= axis < len(shape) else None


def analyze_stage(prepared: PreparedStage) -> LoweringPlan:
    """Resolve every policy decision before creating modules or changing the graph."""
    original, placement = prepared.module, prepared.placement
    if placement.side == "trainer" and placement.tp.size > 1 and original.plan.gradient_contract_errors:
        raise ShardError("; ".join(original.plan.gradient_contract_errors))
    missing = original.meta.get("isoexec_root_layout_missing", ("<native input contract missing>",))
    if placement.cp.size > 1 and missing:
        raise ShardError(f"CP root tensor ownership is unspecified for {missing}; "
                         "the native CaptureInputs.root_layouts must declare each tensor leaf as global metadata "
                         "or cp_local tokens with its token axis")
    sp = bool(placement.sp and placement.tp.size > 1)
    layouts: dict[fx.Node, bool] = {}
    parameter_sources: dict[fx.Node, set[str]] = {}
    contributions = list(original.plan.tp_gradient_contributions) if (
        placement.side == "trainer" and placement.tp.size > 1 and not sp) else []
    plans: list[NodePlan] = []
    sources = cast(Mapping[Any, ValueSource], original.meta.get("isoexec_metadata_sources", {}))
    bindings = {binding.local_name: binding for binding in prepared.bindings}
    identities = {id(original.get_parameter(binding.local_name)): binding.canonical_name
                  for binding in prepared.bindings if binding.kind == "parameter"}
    root_names = {value.name for value in original.plan.inputs if value.source == "root"}
    extra_roots: list[str] = []
    token_symbols = set().union(*(dimension.node.expr.free_symbols for node in original.graph.nodes
                                 for dimension in (_token_dimension(node),) if isinstance(dimension, torch.SymInt)))
    head = None
    nodes_by_name = {node.name: node for node in original.graph.nodes}

    def record(names: set[str], partial: bool, node: fx.Node, domain: GradientDomain) -> None:
        if node.name not in original.plan.gradient_live_nodes:
            return
        for name in sorted(names):
            parameter = original.get_parameter(name)
            if parameter.requires_grad:
                contributions.append(GradientContribution(identities[id(parameter)], name, node.name, domain, partial))

    for node in original.graph.nodes:
        sequence = bool(sp and tensor_shape(node) is not None and node.meta.get("isoexec_sequence_stream", False))
        action = RewriteAction.COPY
        scatters: tuple[str, ...] = ()
        scatter_output = False
        kwargs: tuple[tuple[str, Any], ...] = ()
        inputs: tuple[str, ...] = ()
        check = None
        component_node = None
        recipe = None
        metadata_roots: tuple[str, ...] = ()
        reshape_source = None
        metadata_name = None

        if node.op == "placeholder":
            scatter_output = bool(sequence and placement.side == "engine")
        elif node.op == "call_module" and isinstance(original.get_submodule(str(node.target)), Component):
            component = cast(Component, original.get_submodule(str(node.target)))
            contract = token_contract(component)
            effect = None if contract is None else contract.effect
            tensors = tensor_nodes((node.args, node.kwargs))
            if sp and contract is None:
                raise ShardError(f"{node.target}: component has no native token-layout declaration")
            if sp and (effect is TokenLayoutEffect.DECODER or (effect is TokenLayoutEffect.HEAD and placement.side == "trainer")):
                if tensors and not layouts.get(tensors[0], False):
                    scatters = (tensors[0].name,)
            if isinstance(component, LMHead):
                if effect is not TokenLayoutEffect.HEAD:
                    raise ShardError(f"{node.target}: terminal LMHead must declare the HEAD token-layout effect")
                head = node.name
                if placement.side == "engine":
                    kwargs = (("replicated_tokens", True),)
                elif placement.tp.size > 1 and node.kwargs.get("replicated_tokens", False):
                    raise ShardError(f"{node.target}: trainer TP requires the head's normal input-gradient seam; "
                                     "replicated_tokens=True belongs to the engine sampler contract")
                if placement.side == "trainer" and placement.tp.size > 1 and component.vocab < component.padded_vocab // placement.tp.size:
                    raise ShardError(f"{node.target}: real vocabulary is smaller than a local padded shard; "
                                     "trainer vocabulary masking needs a supported head boundary contract")
            inputs = tuple(source.name for source in tensors)
            action = RewriteAction.COMPONENT
            sequence = bool(sp and (effect in (TokenLayoutEffect.DECODER, TokenLayoutEffect.EMBEDDING)
                                    or any(layouts.get(source, False) for source in tensors)))
            if effect is TokenLayoutEffect.HEAD:
                sequence = False
            if sp and placement.side == "trainer" and node.name in original.plan.gradient_live_nodes:
                for path, child in component.named_modules():
                    if isinstance(child, Component):
                        partial = {f"{node.target}.{path + '.' if path else ''}{name}"
                                   for name, parameter in child.named_parameters(recurse=False)
                                   if child.tensor_axes()[name].reduce == "sum_over_tp" and parameter.requires_grad}
                        record(partial, True, node, GradientDomain.COMPONENT)
                norms = set(f"{node.target}.{path + '.' if path else ''}{name}"
                            for path, child in component.named_modules()
                            if isinstance(child, Component) and child.SEQUENCE_GRADIENT_REDUCTION
                            for name, _ in child.named_parameters(recurse=False))
                if effect is TokenLayoutEffect.PRESERVE:
                    # Its output may be broadcast or scattered by a later use.
                    # Those consumers determine this same contribution's
                    # ownership; recording it here would invent a second path.
                    parameter_sources[node] = set().union(*(parameter_sources.get(source, set()) for source in tensors), norms)
                elif effect in (TokenLayoutEffect.DECODER, TokenLayoutEffect.HEAD):
                    record(norms, sequence, node, GradientDomain.NORMALIZATION)
                    for source in tensors:
                        record(parameter_sources.get(source, set()), bool(layouts.get(source, False) and source.name not in scatters),
                               node, GradientDomain.FUNCTIONAL)
        elif node.op == "call_function" and node.target is _checked_output:
            source = nodes_by_name[node.meta.get("isoexec_component", cast(fx.Node, node.args[0]).name)]
            component = cast(Component, original.get_submodule(str(source.target)))
            contract = token_contract(component)
            effect = None if contract is None else contract.effect
            width = None
            if effect is TokenLayoutEffect.HEAD:
                assert isinstance(component, LMHead)
                width = component.vocab if placement.side == "engine" or placement.tp.size == 1 else component.padded_vocab // placement.tp.size
            check = BoundaryCheck(None if contract is None else contract.token_axis,
                                  placement.tp.size if sp and effect is TokenLayoutEffect.HEAD and placement.side == "trainer" else 1,
                                  width, bool(effect is TokenLayoutEffect.HEAD and placement.side == "trainer" and placement.tp.size > 1))
            action, component_node = RewriteAction.CHECK_OUTPUT, source.name
            sequence = layouts.get(source, False)
            parameter_sources[node] = parameter_sources.get(source, set()).copy()
            scatter_output = bool(sp and effect is TokenLayoutEffect.EMBEDDING)
        elif node.meta.get("isoexec_component"):
            source = cast(fx.Node, node.args[0])
            sequence = layouts.get(source, False)
            parameter_sources[node] = parameter_sources.get(source, set()).copy()
        else:
            if node.op == "get_attr" and str(node.target) in bindings:
                binding = bindings[str(node.target)]
                spec = prepared.specs.get(binding.canonical_name)
                if spec is not None and (spec.sharded or (spec.expert_id is not None and placement.ep.size > 1)):
                    raise ShardError(f"{node.target}: authored functional work consumes a sharded parameter; "
                                     "use an existing component that owns its native collectives")
                parameter_sources[node] = ({str(node.target)} if binding.kind == "parameter"
                                          and node.name in original.plan.gradient_live_nodes else set())
            tensors = tensor_nodes((node.args, node.kwargs))
            sequenced = tuple(source for source in tensors if layouts.get(source, False))
            inherited = (set().union(*(parameter_sources.get(source, set()) for source in gradient_inputs(node)))
                         if node.name in original.plan.gradient_live_nodes else set())
            parameter_sources.setdefault(node, inherited)
            partitioned = sequenced or (tuple(source for source in tensors if source.meta.get("isoexec_context_token_axis") is not None)
                                       if placement.cp.size > 1 else ())
            functional = functional_effect(node, partitioned, sequenced) if node.op == "call_function" else None
            scalar = node.meta.get("val")
            if (placement.cp.size > 1 and isinstance(scalar, (torch.SymInt, torch.SymFloat, torch.SymBool))
                    and scalar.node.expr.free_symbols & token_symbols and _scalar_as_data(node)):
                raise ShardError(f"{node.name}: CP token shape used as numerical data needs an explicit global "
                                 "token-metadata contract; token-wise operations remain supported")
            if sp and node.op == "call_function" and isinstance(scalar, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                try:
                    recipe = scalar_recipe(node, sources)
                except ValueError as exc:
                    raise ShardError(f"{node.name}: SP scalar metadata cannot be lowered: {exc}") from exc
                action = RewriteAction.METADATA
                metadata_name = f"_isoexec_native_metadata_{len(plans)}"
                if hasattr(original, metadata_name):
                    raise ShardError(f"{metadata_name}: authored path collides with native metadata binding")
                metadata_roots = tuple(dict.fromkeys(source.root for _, source in recipe.bindings))
                for name in metadata_roots:
                    if name not in root_names and name not in extra_roots:
                        extra_roots.append(name)
            elif functional is not None and functional.action is FunctionalAction.POINTWISE:
                action, scatters = RewriteAction.POINTWISE, functional.scatter_inputs
                if placement.side == "trainer":
                    complete = set()
                    for source in tensors:
                        names = parameter_sources.get(source, set())
                        partial = source.name not in scatters
                        record(names, partial, node, GradientDomain.FUNCTIONAL)
                        if not partial:
                            complete.update(names)
                    parameter_sources[node] = inherited - complete
            elif functional is not None and functional.action is FunctionalAction.RESHAPE:
                action, reshape_source = RewriteAction.RESHAPE, functional.reshape_source
            elif sp and sequenced and placement.side == "trainer":
                record(inherited, True, node, GradientDomain.FUNCTIONAL)
            sequence = bool(sequenced)
        if scatter_output:
            sequence = True
        layouts[node] = sequence
        plans.append(NodePlan(node.name, action, sequence, scatters, scatter_output, inputs, kwargs, check,
                              component_node, recipe, metadata_roots, reshape_source, metadata_name))

    scatter_name = "_isoexec_native_sp_scatter" if sp else None
    gather_name = "_isoexec_native_sp_gather" if sp else None
    for name in (scatter_name, gather_name):
        if name is not None and hasattr(original, name):
            raise ShardError(f"{name}: authored path collides with a native movement binding")
    _validate_gradient_contributions(contributions)
    partial_canonical = {use.canonical for use in contributions if use.partial}
    tp_parameters = frozenset(binding.local_name for binding in prepared.bindings
                              if binding.kind == "parameter" and binding.canonical_name in partial_canonical)
    return LoweringPlan(
        nodes=tuple(plans),
        extra_roots=tuple(extra_roots),
        head_node=head,
        scatter_name=scatter_name,
        gather_name=gather_name,
        external_gather=bool(sp and placement.side == "engine"),
        tp_gradient_parameters=tp_parameters,
    )
