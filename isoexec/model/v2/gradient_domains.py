"""Immutable canonical gradient-use facts derived before stage partitioning."""

from dataclasses import dataclass
from enum import Enum
import operator
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import fx

from isoexec.nn.component import Component
from isoexec.nn.inspect import Inventory


# These exact ATen operations copy Tensor metadata or detach it; they have no
# input adjoint. Export metadata alone cannot establish this: opaque component
# boundaries also produce FakeTensors without differentiability information.
_METADATA_ONLY_TENSOR_OPS = frozenset({
    torch.ops.aten.detach.default, torch.ops.aten.detach_copy.default,
    torch.ops.aten.empty_like.default, torch.ops.aten.ones_like.default,
    torch.ops.aten.zeros_like.default, torch.ops.aten.full_like.default,
    torch.ops.aten.rand_like.default, torch.ops.aten.randn_like.default,
})

# Exact ATen output adjoints. Native norm outputs 1/2 are floating saved
# statistics without output adjoints; dtype alone cannot establish this.
# None means every selected Tensor in the variable-length Tensor list.
_TUPLE_OUTPUT_ADJOINTS = MappingProxyType({
    torch.ops.aten.max.dim: frozenset({0}),
    torch.ops.aten.min.dim: frozenset({0}),
    torch.ops.aten.sort.default: frozenset({0}),
    torch.ops.aten.sort.stable: frozenset({0}),
    torch.ops.aten.topk.default: frozenset({0}),
    torch.ops.aten.split.Tensor: None,
    torch.ops.aten.split_with_sizes.default: None,
    torch.ops.aten.unbind.int: None,
    torch.ops.aten.native_layer_norm.default: frozenset({0}),
    torch.ops.aten.native_batch_norm.default: frozenset({0}),
})


class GradientDomain(Enum):
    COMPONENT = "component"
    NORMALIZATION = "normalization"
    FUNCTIONAL = "functional"


@dataclass(frozen=True)
class GradientContribution:
    canonical: str
    local_name: str
    node: str
    domain: GradientDomain
    partial: bool


def _differentiable_paths(value: Any, prefix: tuple[int | str, ...] = ()) -> set[tuple[int | str, ...]]:
    if isinstance(value, torch.Tensor):
        return {prefix} if value.is_floating_point() or value.is_complex() else set()
    if isinstance(value, (tuple, list)):
        return set().union(*(_differentiable_paths(child, (*prefix, index)) for index, child in enumerate(value)))
    if isinstance(value, Mapping):
        return set().union(*(_differentiable_paths(child, (*prefix, key)) for key, child in value.items()
                             if isinstance(key, (int, str))))
    return set()


def gradient_inputs(node: fx.Node) -> tuple[fx.Node, ...]:
    """Possible input adjoints, excluding metadata factories and witnesses."""
    if node.target in _METADATA_ONLY_TENSOR_OPS:
        return ()
    if node.target is operator.getitem and isinstance(node.args[0], fx.Node):
        source, key = node.args[0], node.args[1]
        value = source.meta.get("val")
        if isinstance(value, (tuple, list)) and type(key) is int:
            index = key if key >= 0 else len(value) + key
            if not _differentiable_paths(value[index]):
                return ()
            if isinstance(source.target, torch._ops.OpOverload) and source.target in _TUPLE_OUTPUT_ADJOINTS:
                outputs = _TUPLE_OUTPUT_ADJOINTS[source.target]
                if outputs is not None and index not in outputs:
                    return ()
    parents = node.args[:1] if node.meta.get("isoexec_validation") else node.all_input_nodes
    return tuple(source for source in parents if isinstance(source, fx.Node))


@dataclass(frozen=True)
class GradientLiveness:
    nodes: frozenset[fx.Node]
    errors: tuple[str, ...]


def gradient_liveness(program: fx.GraphModule) -> GradientLiveness:
    """Follow selected floating/complex leaves, rather than a whole tuple's dtype.

    Export's opaque components intentionally have no autograd metadata. Tensor
    dtypes identify possible adjoints; exact detach/factory operations stop them.
    A tuple selection carries only its selected leaf, so casting integer indices
    to floating point cannot introduce an adjoint to the tuple producer.
    """
    live: dict[fx.Node, set[tuple[int | str, ...]]] = {}
    errors: dict[str, str] = {}

    def mark(node: fx.Node, paths: set[tuple[int | str, ...]] | None = None) -> None:
        allowed = _differentiable_paths(node.meta.get("val"))
        selected = allowed if paths is None else allowed & paths
        component = node.op == "call_module" and isinstance(program.get_submodule(str(node.target)), Component)
        if selected and isinstance(node.meta.get("val"), (tuple, list)) and not component:
            if not isinstance(node.target, torch._ops.OpOverload) or node.target not in _TUPLE_OUTPUT_ADJOINTS:
                # Preserve graph representability at PP partitioning. Native
                # trainer TP admission refuses this unqualified use later.
                errors[node.name] = (f"{node.name} ({node.target}): selected floating tuple/list output has no "
                                     "qualified ATen output-adjoint contract; use a qualified Tensor operation "
                                     "or an existing component that owns its gradient semantics")
            else:
                outputs = _TUPLE_OUTPUT_ADJOINTS[node.target]
                if outputs is not None:
                    selected = {path for path in selected if path and path[0] in outputs}
        if selected:
            live.setdefault(node, set()).update(selected)

    for node in reversed(tuple(program.graph.nodes)):
        if node.op != "output" and node not in live:
            continue
        if node.target in _METADATA_ONLY_TENSOR_OPS:
            continue
        if node.target is operator.getitem and isinstance(node.args[0], fx.Node):
            if not gradient_inputs(node):
                continue
            source, key = node.args[0], node.args[1]
            value = source.meta.get("val")
            if isinstance(value, (tuple, list)) and type(key) is int:
                index = key if key >= 0 else len(value) + key
                mark(source, {(index, *path) for path in live[node]})
                continue
            if isinstance(value, Mapping) and isinstance(key, (int, str)):
                mark(source, {(key, *path) for path in live[node]})
                continue
        for source in gradient_inputs(node):
            mark(source)
    return GradientLiveness(frozenset(live), tuple(errors.values()))


def replicated_gradient_contributions(program: fx.GraphModule, inventory: Inventory,
                                     live: frozenset[fx.Node] | None = None
                                     ) -> tuple[GradientContribution, ...]:
    """Snapshot global TP-only use domains before PP removes their producers.

    Component declarations own their internal reductions. Authored Tensor work
    runs on replicated tokens when SP is off; native input adjoints already
    reconstruct its complete gradient. Metadata reads and detached paths do not
    contribute. These facts retain names and declarations, never a global model.
    """
    canonical = {name: name for name in inventory}
    for tie in inventory.ties:
        canonical.update({name: tie.logical for name in tie.aliases})
    live = gradient_liveness(program).nodes if live is None else live
    sources: dict[fx.Node, set[str]] = {}
    contributions = []
    for node in program.graph.nodes:
        if node not in live:
            continue
        if node.op == "get_attr" and str(node.target) in canonical:
            name = str(node.target)
            parameter = program.get_parameter(name)
            if parameter.requires_grad and inventory[canonical[name]].shard.kind == "replicated":
                sources[node] = {name}
        elif node.op == "call_module":
            component = program.get_submodule(str(node.target))
            if isinstance(component, Component):
                for name in sorted(set().union(*(sources.get(source, set()) for source in gradient_inputs(node)))):
                    contributions.append(GradientContribution(canonical[name], name, node.name,
                                                              GradientDomain.FUNCTIONAL, False))
                for path, child in component.named_modules():
                    if not isinstance(child, Component):
                        continue
                    for name, parameter in child.named_parameters(recurse=False):
                        full_name = ".".join(part for part in (str(node.target), path, name) if part)
                        axis = child.tensor_axes()[name]
                        if parameter.requires_grad and axis.kind == "replicated":
                            contributions.append(GradientContribution(
                                canonical[full_name], full_name, node.name, GradientDomain.COMPONENT,
                                axis.reduce == "sum_over_tp"))
        elif (node.op == "call_function" and node.target not in _METADATA_ONLY_TENSOR_OPS
              and not node.meta.get("isoexec_validation")):
            inherited = set().union(*(sources.get(source, set()) for source in gradient_inputs(node)))
            sources[node] = inherited
            for name in sorted(inherited):
                contributions.append(GradientContribution(canonical[name], name, node.name,
                                                          GradientDomain.FUNCTIONAL, False))
    return tuple(contributions)
