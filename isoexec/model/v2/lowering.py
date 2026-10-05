"""Mechanically execute a validated LoweringPlan using existing runtime seams."""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch import fx, nn

from isoexec.nn._seams import Seams
from isoexec.nn.component import Component
from isoexec.schema import Placement

from .analysis import LoweringPlan, RewriteAction
from .export_normalize import _checked_output
from .partition import StageModule
from .prepare import PreparedStage
from .values import ScalarRecipe


class _Movement(Component):
    CONTEXT_PARALLEL = "TP token movement within this CP rank's assigned stream"

    def __init__(self, placement: Placement, *, gather: bool) -> None:
        super().__init__(slot_ops={"move": "collectives.sp_gather" if gather else "collectives.sp_scatter"})
        self.gather = gather
        self.apply_placement(placement, site=f"_isoexec_native.stage{placement.pp.rank}.sp_{'gather' if gather else 'scatter'}")

    def _place(self, placement: Placement) -> None:
        seams = Seams(placement, self.site or "<V2 native token layout>")
        self.slots.move = seams.sp_gather() if self.gather else seams.sp_scatter()

    def facts(self) -> Mapping[str, Any]:
        return {"kind": "native_sequence_movement", "gather": self.gather}

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.slots.move(value)


class _MetadataValue(nn.Module):
    def __init__(self, recipe: ScalarRecipe, names: tuple[str, ...]) -> None:
        super().__init__()
        self.recipe, self.names = recipe, names

    def forward(self, *values: Any) -> Any:
        return self.recipe.resolve(dict(zip(self.names, values, strict=True)), {})


def _native_output(value: torch.Tensor, dtype: torch.dtype, path: str, shape: Sequence[int],
                   strides: Sequence[int], device: torch.device, inputs: Sequence[torch.Tensor],
                   token_axis: int | None, token_factor: int, feature_width: int | None,
                   canonical_strides: bool) -> torch.Tensor:
    expected = list(shape)
    if token_axis is not None:
        expected[token_axis] = inputs[0].shape[token_axis] * token_factor
    if feature_width is not None:
        expected[-1] = feature_width
    expected_strides = (torch.empty(tuple(expected), device="meta", dtype=dtype).stride()
                        if canonical_strides else tuple(strides))
    return _checked_output(value, dtype, path, expected, expected_strides, device, inputs)


def rewrite_stage(prepared: PreparedStage, plan: LoweringPlan) -> StageModule:
    """Copy nodes and apply only actions already selected by analysis."""
    original = prepared.module
    root = nn.Module()
    root.training = original.training
    object.__setattr__(root, "meta", dict(original.meta))
    root._modules, root._parameters, root._buffers = (original._modules.copy(), original._parameters.copy(),
                                                     original._buffers.copy())
    if plan.scatter_name is not None:
        root.add_module(plan.scatter_name, _Movement(prepared.placement, gather=False).train(original.training))
    if plan.gather_name is not None:
        root.add_module(plan.gather_name, _Movement(prepared.placement, gather=True).train(original.training))
    graph = fx.Graph()
    env: dict[str, fx.Node] = {}
    roots: dict[str, fx.Node] = {}
    actual_inputs: dict[str, tuple[fx.Node, ...]] = {}
    nodes = {node.name: node for node in original.graph.nodes}
    actions = {action.name: action for action in plan.nodes}
    for node in original.graph.nodes:
        if node.op == "placeholder":
            env[node.name] = graph.node_copy(node, lambda source: env[source.name])
            if any(value.name == node.name and value.source == "root" for value in original.plan.inputs):
                roots[node.name] = env[node.name]
    for name in plan.extra_roots:
        roots[name] = graph.placeholder(name)

    def moved(names: tuple[str, ...]) -> dict[str, fx.Node]:
        assert plan.scatter_name is not None or not names
        result = {name: graph.call_module(cast(str, plan.scatter_name), (env[name],)) for name in names}
        for node in result.values():
            node.meta["isoexec_sequence_sharded"] = True
        return result

    for node in original.graph.nodes:
        action = actions[node.name]
        overrides = moved(action.scatter_inputs)

        def resolve(source: fx.Node) -> fx.Node:
            return overrides.get(source.name, env[source.name])

        if node.op == "placeholder":
            pass
        elif action.action is RewriteAction.COMPONENT:
            arguments, keywords = fx.map_arg(node.args, resolve), fx.map_arg(node.kwargs, resolve)
            env[node.name] = graph.call_module(str(node.target), arguments, {**keywords, **dict(action.keyword_overrides)})
            actual_inputs[node.name] = tuple(overrides.get(name, env[name]) for name in action.tensor_inputs)
        elif action.action is RewriteAction.CHECK_OUTPUT:
            assert action.check is not None and action.component_node is not None
            arguments = list(fx.map_arg(node.args, resolve))
            arguments[6] = actual_inputs[action.component_node]
            shape = list(cast(Sequence[Any], arguments[3]))
            if action.check.token_axis is not None:
                shape[action.check.token_axis] = 0
            arguments[3] = shape
            arguments.extend((action.check.token_axis, action.check.token_factor, action.check.feature_width,
                              action.check.canonical_strides))
            env[node.name] = graph.call_function(_native_output, tuple(arguments))
        elif action.action is RewriteAction.METADATA:
            assert action.metadata_name is not None and action.recipe is not None
            root.add_module(action.metadata_name, _MetadataValue(action.recipe, action.metadata_roots))
            env[node.name] = graph.call_module(action.metadata_name, tuple(roots[name] for name in action.metadata_roots))
        elif action.action is RewriteAction.POINTWISE:
            env[node.name] = graph.call_function(cast(Any, node.target), fx.map_arg(node.args, resolve),
                                                fx.map_arg(node.kwargs, resolve))
        elif action.action is RewriteAction.RESHAPE:
            assert action.reshape_source is not None
            dimensions = list(cast(Sequence[Any], fx.map_arg(node.args[1], resolve)))
            dimensions[0] = graph.call_function(torch.ops.aten.sym_size.int, (env[action.reshape_source], 0))
            env[node.name] = graph.call_function(cast(Any, node.target), (resolve(cast(fx.Node, node.args[0])), dimensions))
        else:
            env[node.name] = graph.node_copy(node, resolve)
        env[node.name].meta.update(nodes[node.name].meta)
        if action.scatter_output:
            assert plan.scatter_name is not None
            env[node.name] = graph.call_module(plan.scatter_name, (env[node.name],))
        # FX assigns fresh names to rewritten validation/movement nodes. Keep
        # the analyzed ownership on the actual output consumed by the split head.
        env[node.name].meta["isoexec_sequence_sharded"] = action.sequence_sharded
    head_name = None if plan.head_node is None else env[plan.head_node].name
    module = StageModule(root, graph, original.plan.index, head_name)
    if plan.external_gather:
        assert plan.gather_name is not None
        module.add_module(plan.gather_name, root.get_submodule(plan.gather_name))
    module.plan = original.plan
    module.meta.update(original.meta)
    graph.eliminate_dead_code()
    live = {node.name for node in graph.nodes}
    module.meta["isoexec_logical_to_lowered"] = tuple((name, node.name) for name, node in env.items()
                                                    if node.name in live)
    module.recompile()
    graph.lint()
    return module
