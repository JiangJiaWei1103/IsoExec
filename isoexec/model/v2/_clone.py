"""Isolate unplaced stage storage without copying export tensor metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from torch import fx, nn

from isoexec.nn.component import Component
from isoexec.nn.head import LMHead

from .partition import StageModule


def clone_stage(stage: StageModule) -> StageModule:
    if any(not parameter.is_meta for parameter in stage.parameters()):
        raise ValueError("Stage materialization requires meta parameters")
    if any(isinstance(module, Component) and module.placed for module in stage.modules()):
        raise ValueError("Clone stages before component placement")

    # A GraphModule deepcopy drops StageModule's custom plan and head programs.
    root, memo = nn.Module(), {}
    root._modules = deepcopy(stage._modules, memo)
    root._parameters = deepcopy(stage._parameters, memo)
    root._buffers = deepcopy(stage._buffers, memo)
    root._non_persistent_buffers_set = stage._non_persistent_buffers_set.copy()
    root.training = stage.training
    object.__setattr__(root, "meta", dict(stage.meta))
    graph, values = fx.Graph(), {}
    head_name: str | None = None
    for node in stage.graph.nodes:
        if node.op == "get_attr":
            name = str(node.target).split(".", 1)[0]
            if not hasattr(root, name):
                value: Any = getattr(stage, name)
                setattr(root, name, deepcopy(value, memo))
        elif node.op == "call_module" and isinstance(stage.get_submodule(str(node.target)), LMHead):
            head_name = node.name
        values[node] = graph.node_copy(node, values.__getitem__)
    cloned = StageModule(root, graph, stage.plan.index, head_name)
    cloned.plan = stage.plan
    for key, hook in stage._forward_pre_hooks.items():
        cloned.register_forward_pre_hook(hook, with_kwargs=key in stage._forward_pre_hooks_with_kwargs)
    graph.lint()
    return cloned
