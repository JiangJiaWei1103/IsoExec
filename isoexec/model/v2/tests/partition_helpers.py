"""Test-only composition of partitioned stage graphs."""

from collections.abc import Sequence
import operator

from torch import fx

from isoexec.model.v2.graph import ExecutionGraph
from isoexec.model.v2.partition import StageModule


def compose_stages(captured: ExecutionGraph, stages: Sequence[StageModule]) -> fx.GraphModule:
    roots = tuple(node for node in captured.program.graph.nodes if node.op == "placeholder")
    graph = fx.Graph()
    values = {node.name: graph.placeholder(node.name, type_expr=node.type) for node in roots}
    names = tuple(f"stage_{index}" for index in range(len(stages)))
    result: fx.Node | None = None
    aux: dict[str, fx.Node] = {}
    for index, stage in enumerate(stages):
        result = graph.call_module(names[index], tuple(values[value.name] for value in stage.plan.inputs))
        if stage.plan.aux_outputs:
            stage_aux = graph.call_function(operator.getitem, (result, 1))
            result = graph.call_function(operator.getitem, (result, 0))
            for name, _ in stage.plan.aux_outputs:
                aux[name] = graph.call_function(operator.getitem, (stage_aux, name))
        if index < len(stages) - 1:
            for offset, value in enumerate(stage.plan.outputs):
                values[value.name] = graph.call_function(operator.getitem, (result, offset))
    if result is None:
        raise ValueError("Cannot compose an empty stage sequence")
    graph.output((result, aux) if aux else result)
    module = fx.GraphModule(dict(zip(names, stages, strict=True)), graph, class_name="PartitionComposition")
    module.training = captured.program.training
    for key, hook in captured.program._forward_pre_hooks.items():
        module.register_forward_pre_hook(hook, with_kwargs=key in captured.program._forward_pre_hooks_with_kwargs)
    return module


__all__ = ["compose_stages"]
