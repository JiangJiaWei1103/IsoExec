"""Utilities for splitting graph body and head for native vLLM calls."""

import inspect
from typing import cast

from torch import fx

from isoexec.nn import LMHead


def _split_body_and_head(module: fx.GraphModule) -> tuple[fx.GraphModule, LMHead | None]:
    """Split a captured graph into body and terminal LMHead in place.

    ``module`` is modified and returned as the body; pass a clone to keep the
    source unchanged. The head is removed from its children and shares local
    tied parameters with the body. The body returns the head's hidden input;
    auxiliary outputs are omitted because inference does not consume them.
    A PP stage without an LMHead is returned unchanged with None.
    """
    body = module
    output = next(node for node in body.graph.nodes if node.op == "output")
    # Capture guarantees one terminal LMHead, regardless of the output container.
    head_node = next((node for node in body.graph.nodes if node.op == "call_module"
                      and isinstance(body.get_submodule(str(node.target)), LMHead)), None)
    if head_node is None:
        return body, None
    head = cast(LMHead, body.get_submodule(str(head_node.target)))
    arguments = inspect.signature(head.forward).bind(*head_node.args, **head_node.kwargs)
    hidden = cast(fx.Node, arguments.arguments["hidden"])
    output.args = (hidden,)
    output.meta = dict(hidden.meta)
    body.graph.eliminate_dead_code()
    body.delete_all_unused_submodules()
    body.graph.lint()
    body.recompile()
    return body, head
