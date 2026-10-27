"""Capture mode-specific programs before placement and borrow one storage owner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
from torch import fx, nn

from isoexec.nn.component import Component
from isoexec.nn.head import LMHead
from isoexec.schema import ShardError

from .artifacts import DefinitionIdentity, artifact_digest
from .capture import capture
from .graph import ExecutionGraph
from .partition import StageModule
from .prepare import ModelPreparation, PreparedStage, prepare_model
from .source import ModelSource
from .text import CaptureInputs


def capture_profiles(source: ModelSource, raw: Mapping[str, Any], model: nn.Module, inputs: CaptureInputs,
                     *, training: bool) -> tuple[ModelPreparation, dict[bool, ExecutionGraph]]:
    """One unplaced author model; both semantic branches contribute to identity."""
    graphs, preparations, documents = {}, {}, {}
    try:
        for mode in (True, False):
            model.train(mode)
            graph = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes,
                            root_layouts=inputs.root_layouts, seq=inputs.seq)
            preparation = prepare_model(source, model, graph, raw_config=raw)
            assert preparation.identity_document is not None
            graphs[mode], preparations[mode] = graph, preparation
            documents[mode] = dict(preparation.identity_document)
        primary, evaluation = preparations[training], preparations[False]
        if (preparations[True].metadata.inventory != evaluation.metadata.inventory
                or [(layer.index, layer.path) for layer in graphs[True].layers]
                != [(layer.index, layer.path) for layer in graphs[False].layers]
                or graphs[True].contract != graphs[False].contract
                or documents[True]["authored_sites"] != documents[False]["authored_sites"]):
            raise ShardError("V2 train/eval profiles must retain the same logical layers, component calls, state and tensor inventory")
        facts = [documents[mode]["definition_identity"] for mode in (True, False)]
        stable = ("package_artifact", "component_implementation", "dependency_artifacts")
        if any(facts[0][key] != facts[1][key] for key in stable):
            raise ShardError("V2 definition artifacts changed between train/eval capture")
        semantic = (facts[0]["semantic_graph"] if facts[0]["semantic_graph"] == facts[1]["semantic_graph"]
                    else artifact_digest({"train": facts[0]["semantic_graph"], "eval": facts[1]["semantic_graph"]}))
        identity = DefinitionIdentity(facts[0]["package_artifact"], semantic,
                                      facts[0]["component_implementation"], facts[0]["dependency_artifacts"])
        document = {**documents[training], "definition_identity": identity.to_dict(),
                    "mode_profiles": {"train": facts[0]["semantic_graph"], "eval": facts[1]["semantic_graph"]}}
        return replace(primary, identity=identity.digest, identity_document=document), graphs
    finally:
        model.train(training)


def _put(root: nn.Module, path: str, value: Any, *, kind: str) -> None:
    parts = path.split(".")
    current = root
    for part in parts[:-1]:
        if part not in current._modules:
            current.add_module(part, nn.Module())
        child = current._modules[part]
        if child is None:
            raise ShardError(f"{path}: a mode profile namespace is absent")
        current = child
    if kind == "module":
        current.add_module(parts[-1], value)
    elif kind == "parameter":
        current.register_parameter(parts[-1], value)
    elif kind == "buffer":
        current.register_buffer(parts[-1], value, persistent=False)
    else:
        setattr(current, parts[-1], value)


def borrow_profile(prepared: PreparedStage, template: StageModule, *, training: bool) -> StageModule:
    """Borrow placed components/weights; profile guards/constants remain local."""
    primary = prepared.module.plan
    weighted = lambda plan: tuple(binding for binding in plan.tensors if binding.kind == "parameter" or binding.synced)
    boundary = lambda values: tuple((value.source, value.kind, value.shape, value.dtype) for value in values)
    if (template.plan.layers != primary.layers or weighted(template.plan) != weighted(primary)
            or template.plan.contract != primary.contract or template.plan.module_paths != primary.module_paths
            or tuple(name for name, _ in template.plan.aux_outputs) != tuple(name for name, _ in primary.aux_outputs)
            or boundary(template.plan.inputs) != boundary(primary.inputs)
            or boundary(template.plan.outputs) != boundary(primary.outputs)):
        raise ShardError("V2 train/eval stages require the same storage, state and native PP boundary layouts")
    owner, root = prepared.module, nn.Module()
    root.training = training
    object.__setattr__(root, "meta", dict(template.meta))
    parameters = {binding.local_name for binding in prepared.bindings if binding.kind == "parameter"}
    synced = {binding.local_name for binding in prepared.bindings if binding.synced}
    tensor = next(iter(owner.parameters()), None)
    if tensor is None:
        tensor = next(iter(owner.buffers()), None)
    device = torch.device("cpu") if tensor is None else tensor.device
    graph, nodes = fx.Graph(), {}
    head = None
    for node in template.graph.nodes:
        target = str(node.target)
        if node.op == "call_module":
            authored = template.get_submodule(target)
            module = owner.get_submodule(target) if isinstance(authored, Component) else authored
            _put(root, target, module, kind="module")
            if isinstance(module, LMHead):
                head = node.name
        elif node.op == "get_attr":
            if target in parameters:
                _put(root, target, owner.get_parameter(target), kind="parameter")
            elif target in synced:
                _put(root, target, owner.get_buffer(target), kind="buffer")
            else:
                value = template
                for part in target.split("."):
                    value = getattr(value, part)
                if isinstance(value, torch.Tensor):
                    if value.is_meta:
                        raise ShardError(f"{target}: mode profile constant has no initialized value")
                    _put(root, target, value.detach().to(device=device, copy=True), kind="buffer")
                else:
                    _put(root, target, value, kind="attribute")
        nodes[node] = graph.node_copy(node, nodes.__getitem__)
    result = StageModule(root, graph, template.plan.index, head)
    result.plan = template.plan
    graph.lint()
    return result


__all__ = ["capture_profiles", "borrow_profile"]
