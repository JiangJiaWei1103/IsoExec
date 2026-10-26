"""Split the captured terminal head without changing its call or held tensors."""

from __future__ import annotations

from dataclasses import dataclass

from torch import fx

from isoexec.nn.head import LMHead

from .outputs import model_outputs


@dataclass(frozen=True)
class HeadPrograms:
    body: fx.GraphModule
    head: fx.GraphModule
    inputs: tuple[str, ...]


def split_head(program: fx.GraphModule, head_name: str) -> HeadPrograms:
    """Return a tuple-producing body and a tensor-producing terminal head.

    ``inputs`` names the body outputs in head-argument order. Held attributes
    stay in their consuming module instead of becoming activation payloads.
    """
    nodes = tuple(program.graph.nodes)
    heads = tuple(node for node in nodes if node.op == "call_module"
                  and isinstance(program.get_submodule(str(node.target)), LMHead))
    if len(heads) != 1 or heads[0].name != head_name:
        raise ValueError(f"Expected one terminal LMHead named {head_name!r}")
    head_node = heads[0]
    head_index = nodes.index(head_node)
    suffix = nodes[head_index:]
    if not suffix or suffix[-1].op != "output":
        raise ValueError("The terminal head must return one tensor value")
    if any(node is not head_node and node.op not in ("get_attr", "output")
           and not node.meta.get("isoexec_validation") for node in suffix):
        raise ValueError("Only captured output validation may follow the terminal LMHead")
    primary, aux = model_outputs(suffix[-1].args[0])
    returned = primary
    while isinstance(returned, fx.Node) and returned.meta.get("isoexec_validation"):
        returned = returned.args[0]
    if returned is not head_node:
        raise ValueError("The program must return its terminal LMHead result")

    suffix_set = set(suffix)
    required = {value for node in suffix[:-1] for value in node.all_input_nodes if value not in suffix_set}
    boundaries = tuple(node for node in nodes[:head_index] if node in required and node.op != "get_attr")
    attributes = tuple(node for node in nodes[:head_index] if node in required and node.op == "get_attr")

    body_graph = fx.Graph()
    body_values: dict[fx.Node, fx.Node] = {}
    for node in nodes[:head_index]:
        body_values[node] = body_graph.node_copy(node, body_values.__getitem__)
    body_output = tuple(body_values[node] for node in boundaries)
    body_graph.output((body_output, {name: body_values[node] for name, node in aux.items()}) if aux else body_output)
    body = fx.GraphModule(program, body_graph)
    body_graph.eliminate_dead_code()
    body_graph.lint()
    body.recompile()
    body.delete_all_unused_submodules()
    body.training = program.training
    for key, hook in program._forward_pre_hooks.items():
        body.register_forward_pre_hook(hook, with_kwargs=key in program._forward_pre_hooks_with_kwargs)

    head_graph = fx.Graph()
    head_values: dict[fx.Node, fx.Node] = {}
    for node in boundaries:
        placeholder = head_graph.placeholder(node.name, type_expr=node.type)
        placeholder.meta.update(node.meta)
        head_values[node] = placeholder
    for node in (*attributes, *suffix[:-1]):
        head_values[node] = head_graph.node_copy(node, head_values.__getitem__)
    head_graph.output(head_values[primary])
    head = fx.GraphModule(program, head_graph)
    head_graph.lint()
    head.training = program.training
    return HeadPrograms(body, head, tuple(node.name for node in boundaries))
