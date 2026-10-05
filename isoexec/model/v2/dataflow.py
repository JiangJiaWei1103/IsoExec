"""Backend-neutral token provenance and graph metadata inspection."""

from typing import Any

import torch
from torch import fx, nn

from isoexec.schema import ShardError
from isoexec.schema.token_layout import TokenLayoutContract, TokenLayoutEffect


def token_contract(module: nn.Module) -> TokenLayoutContract | None:
    value = getattr(module, "NATIVE_LAYOUT", None)
    if value is None:
        return None
    if not isinstance(value, TokenLayoutContract):
        raise ShardError(f"{type(module).__name__}: unknown token layout declaration {value!r}; "
                         "provide a closed TokenLayoutContract")
    if value.token_axis != 0:
        raise ShardError(f"{type(module).__name__}: token axis {value.token_axis} needs a supported layout rule; "
                         "the current component envelope preserves axis 0")
    return value


def annotate_dataflow(program: fx.GraphModule) -> None:
    """Describe token-stream provenance before partition removes producers."""
    for node in program.graph.nodes:
        inherited = any(parent.meta.get("isoexec_sequence_stream", False) for parent in node.all_input_nodes)
        context_axis = next((parent.meta["isoexec_context_token_axis"] for parent in node.all_input_nodes
                             if parent.meta.get("isoexec_context_token_axis") is not None), None)
        if "isoexec_root_context_axis" in node.meta:
            context_axis = node.meta["isoexec_root_context_axis"]
        if node.op == "call_module":
            contract = token_contract(program.get_submodule(str(node.target)))
            effect = None if contract is None else contract.effect
            inherited = effect in (TokenLayoutEffect.EMBEDDING, TokenLayoutEffect.DECODER) or (
                effect is TokenLayoutEffect.PRESERVE and inherited)
            if effect in (TokenLayoutEffect.EMBEDDING, TokenLayoutEffect.DECODER):
                context_axis = 0
        node.meta["isoexec_sequence_stream"] = bool(inherited)
        node.meta["isoexec_context_token_axis"] = context_axis if tensor_shape(node) is not None else None


def tensor_shape(node: fx.Node) -> tuple[Any, ...] | None:
    value = node.meta.get("val")
    return tuple(value.shape) if isinstance(value, torch.Tensor) else None


def equal_dimension(left: Any, right: Any) -> bool:
    return (left.node.expr if isinstance(left, torch.SymInt) else left) == (
        right.node.expr if isinstance(right, torch.SymInt) else right)


def tensor_nodes(value: Any) -> tuple[fx.Node, ...]:
    found: list[fx.Node] = []
    fx.map_arg(value, lambda node: found.append(node) if tensor_shape(node) is not None else None)
    return tuple(found)
