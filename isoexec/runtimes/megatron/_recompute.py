"""Activation checkpoints over compiled native layers without changing state names."""

from __future__ import annotations

import operator
from dataclasses import replace

import torch
from torch import fx

from isoexec.schema import SequenceContext


def checkpoint_layers(graph_module: fx.GraphModule, *, span: int = 1) -> tuple:
    """Compile complete authored decoder-layer regions, preserving registered state.

    Regions share the existing components and their Parameters. Their compiled
    GraphModules live in callable closures, outside the parent's registered
    module tree, so DDP, loading and export retain their original names/objects.
    No interpreter or per-node dispatch runs during forward or recomputation.
    """
    if type(span) is not int or span < 1:
        raise ValueError("Native uniform recompute requires a positive integer layer span")
    graph = graph_module.graph
    layers = dict.fromkeys(node.meta["isoexec_logical_layer"] for node in graph.nodes
                           if "isoexec_logical_layer" in node.meta and node.op not in ("placeholder", "get_attr", "output"))
    if not layers:
        raise ValueError("Native full recompute requires captured logical decoder-layer boundaries")
    boundaries = list(layers)
    regions = []
    for start in range(0, len(boundaries), span):
        group = tuple(boundaries[start:start + span])
        nodes = [node for node in graph.nodes if node.meta.get("isoexec_logical_layer") in group
                 and node.op not in ("placeholder", "get_attr", "output")]
        if any(getattr(getattr(node.target, "_schema", None), "is_mutable", False) for node in nodes):
            raise ValueError("Native full recompute requires functional layer operations")
        owned = set(nodes)
        external = {source for node in nodes for source in node.all_input_nodes
                    if source not in owned and source.op != "get_attr"}
        inputs = [node for node in graph.nodes if node in external]
        order = {node: index for index, node in enumerate(graph.nodes)}
        if any(order[node] >= order[nodes[0]] for node in inputs):
            raise ValueError("Native full recompute requires layer inputs before their region")
        outputs = [node for node in nodes if any(user not in owned for user in node.users)]
        if not outputs:
            raise ValueError("Native full recompute found a layer region without live outputs")
        region_graph = fx.Graph()
        values = {node: region_graph.placeholder(node.name) for node in inputs}

        def value(node, values=values, region_graph=region_graph):
            if node not in values:
                if node.op != "get_attr":
                    raise ValueError(f"Unresolved checkpoint region input: {node.name}")
                values[node] = region_graph.get_attr(str(node.target))
            return values[node]

        for node in nodes:
            values[node] = region_graph.node_copy(node, value)
        region_graph.output(tuple(values[node] for node in outputs))
        region_graph.lint()
        program = fx.GraphModule(graph_module, region_graph)
        program.training = graph_module.training
        run = _layer_forward(program)
        run.__name__ = run.__qualname__ = f"_checkpoint_layers_{start}"
        run.layer_paths = tuple(path for _, path in group)
        run.node_names = tuple(node.name for node in nodes)
        with graph.inserting_before(nodes[0]):
            call = graph.call_function(run, tuple(inputs))
            for index, node in enumerate(outputs):
                selected = graph.call_function(operator.getitem, (call, index))
                selected.meta.update(node.meta)
                # This node is the external result, not another region member.
                selected.meta.pop("isoexec_logical_layer", None)
                node.replace_all_uses_with(selected)
        for node in reversed(nodes):
            graph.erase_node(node)
        regions.append(run)
    for node in tuple(graph.nodes):
        if node.op == "get_attr" and not node.users:
            graph.erase_node(node)
    graph.lint()
    graph_module.recompile()
    return tuple(regions)


def _layer_forward(program: fx.GraphModule):
    def run(*values):
        def invoke_values(arguments):
            contexts = {}
            fresh = []
            for value in arguments:
                if isinstance(value, SequenceContext):
                    value = contexts.setdefault(id(value), replace(value, rope_freqs=None, rope_cos_sin=None))
                fresh.append(value)
            return program(*fresh)

        if not run.enabled or not torch.is_grad_enabled():
            return invoke_values(values)
        indices = [index for index, value in enumerate(values) if isinstance(value, torch.Tensor)]
        tensors = tuple(values[index] for index in indices)
        if not tensors:
            raise ValueError("Native full recompute requires a tensor activation input")
        anchor = torch.empty((), device=tensors[0].device, dtype=torch.float32, requires_grad=True)
        metadata = [None if isinstance(value, torch.Tensor) else value for value in values]

        def invoke(*saved):
            arguments = list(metadata)
            for index, tensor in zip(indices, saved[:-1], strict=True):
                arguments[index] = tensor
            return invoke_values(arguments)

        from megatron.core import tensor_parallel

        result = tensor_parallel.checkpoint(invoke, False, *tensors, anchor)
        # External authored expressions may modify a region output in place.
        return tuple(value.clone() if isinstance(value, torch.Tensor) else value for value in result)

    run.enabled = True
    run.program = program
    return run
