"""Portable authored definition identity, distinct from runtime placement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
import hashlib
import inspect
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from torch import fx
from torch._subclasses.fake_tensor import FakeTensor

from isoexec.nn.component import Component
from isoexec.checks.weights import _byte_chunks

from .export_normalize import _checked_output
from .graph import ExecutionGraph
from .source import ModelSource
from .artifacts import DefinitionIdentity, artifact_digest, dependency_artifacts, package_artifact


def _target(value: Any) -> str:
    if isinstance(value, str):
        return value
    schema = getattr(value, "_schema", None)
    if schema is not None:
        return str(schema)
    return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', getattr(value, '__name__', type(value).__qualname__))}"


def authored_identity(source: ModelSource, raw_config: Mapping[str, Any], captured: ExecutionGraph,
                      config_digest: str) -> tuple[str, dict[str, Any]]:
    """Hash role bytes, authored operations/constants and global declarations.

    Package bytes and direct imported artifacts have explicit separate scopes.
    Normalized dataflow and component-forward hashes cover the executed definition;
    resolved OP/toolchain identity remains independently attested by CheckState.
    Example devices, native movement and capture-only validation are excluded.
    """
    files = {}
    roles = []
    for role in ("config", "model", "weight"):
        module = source.weight_module() if role == "weight" else source._module(role)
        roles.append(module)
        filename = getattr(module, "__file__", None)
        if filename is None or not Path(filename).is_file():
            raise ValueError(f"{module.__name__}: V2 identity requires an installed readable source file")
        files[role] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    aliases: dict[fx.Node, fx.Node] = {}
    rows = []
    authored_sites = []
    components = {}
    constants = {}
    weighted_paths = set(captured.inventory.tensors) | set(captured.inventory.buffers)
    for tie in captured.inventory.ties:
        weighted_paths.update(tie.aliases)
    for node in captured.program.graph.nodes:
        if node.target is _checked_output:
            argument = node.args[0]
            if not isinstance(argument, fx.Node):
                raise ValueError("V2 checked component output has no graph producer")
            aliases[node] = argument

    def producer(node: fx.Node) -> fx.Node:
        while node in aliases:
            node = aliases[node]
        return node

    # Only authored data dependencies belong to source identity. Export guards
    # and boundary checks can use different native input profiles/devices.
    live: set[fx.Node] = set()

    def visit(node: fx.Node) -> None:
        node = producer(node)
        if node in live:
            return
        live.add(node)
        fx.map_arg((node.args, node.kwargs), visit)

    for node in captured.program.graph.nodes:
        if node.op == "output":
            visit(node)
    selected = [node for node in captured.program.graph.nodes if node in live]
    ids = {node: index for index, node in enumerate(selected)}

    def value(item: Any) -> Any:
        if isinstance(item, fx.Node):
            return {"node": ids[producer(item)]}
        if item is None or type(item) in (bool, int, float, str):
            return {"type": type(item).__name__, "value": item}
        if isinstance(item, (tuple, list)):
            return {"type": type(item).__name__, "items": [value(child) for child in item]}
        if isinstance(item, Mapping):
            return {"mapping": [[value(key), value(child)] for key, child in sorted(item.items())]}
        if (is_dataclass(item) and not isinstance(item, type)
                and getattr(item, "__dataclass_params__").frozen):
            return {"record": _target(type(item)),
                    "fields": [[field.name, value(getattr(item, field.name))] for field in fields(item)]}
        if isinstance(item, torch.dtype):
            return {"dtype": str(item)}
        if isinstance(item, torch.device):
            return {"device_type": item.type}
        if isinstance(item, slice):
            return {"slice": [value(item.start), value(item.stop), value(item.step)]}
        raise ValueError(f"V2 authored identity cannot encode constant {type(item).__name__}")

    occurrences: dict[str, int] = {}
    input_contract = []
    for node in selected:
        if node.op == "get_attr":
            item: Any = captured.program
            for part in str(node.target).split("."):
                item = getattr(item, part)
            if isinstance(item, torch.Tensor) and str(node.target) not in weighted_paths:
                if item.is_meta or isinstance(item, FakeTensor):
                    raise ValueError(f"{node.target}: V2 definition constants require real immutable tensor bytes")
                digest = hashlib.sha256()
                for chunk in _byte_chunks(item):
                    digest.update(memoryview(chunk.numpy()))
                constants[str(node.target)] = {"shape": list(item.shape), "dtype": str(item.dtype),
                                               "sha256": digest.hexdigest()}
        if node.op == "placeholder":
            kind = node.meta.get("isoexec_input_type")
            input_contract.append({"name": str(node.target), "type": _target(kind),
                                   "contract": node.meta["isoexec_input_contract"],
                                   "token_dtypes": ["int32", "int64"] if node.target == "input_ids" else None})
        if node.op == "call_module":
            module = captured.program.get_submodule(str(node.target))
            if not isinstance(module, Component):
                continue
            path = str(node.target)
            occurrence = occurrences.get(path, 0)
            occurrences[path] = occurrence + 1
            site = f"{path}@{occurrence}"
            node.meta["isoexec_authored_site"] = site
            authored_sites.append(site)
            try:
                code = inspect.getsource(type(module).forward)
            except (OSError, TypeError) as exc:
                raise ValueError(f"{node.target}: component forward source is unavailable for V2 identity") from exc
            components[str(node.target)] = {"type": _target(type(module)), "forward": hashlib.sha256(code.encode()).hexdigest()}
        rows.append({"id": ids[node], "op": node.op, "target": _target(node.target),
                     "args": value(node.args), "kwargs": value(dict(node.kwargs))})
    document = {"schema": 1, "source": source.to_dict(), "role_files": files,
                "raw_config": value(dict(raw_config)), "declarations": config_digest,
                "authored_graph": rows, "authored_sites": authored_sites, "component_code": components,
                "constants": constants,
                "inputs": input_contract,
                "logical_layers": [[layer.index, layer.path] for layer in captured.layers],
                "state": {"declarations": value([asdict(decl) for decl in captured.contract.state_decls]),
                          "references": value([asdict(ref) for ref in captured.contract.state_refs]),
                          "op_facts": value(captured.contract.op_facts)}}
    package = package_artifact(import_module(source.package))
    dependencies = dependency_artifacts(tuple(roles), source.package)
    semantic = {key: document[key] for key in ('raw_config', 'declarations', 'authored_graph',
                                             'authored_sites', 'constants', 'inputs', 'logical_layers', 'state')}
    identity = DefinitionIdentity(package['sha256'], artifact_digest(semantic), artifact_digest(components),
                                  artifact_digest(dependencies))
    document.update(package_artifact=package, dependency_artifacts=dependencies,
                    definition_identity=identity.to_dict())
    return identity.digest, document


__all__ = ["authored_identity"]
