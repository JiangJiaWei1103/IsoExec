"""Primitives for cloning stage graph modules with their registered state."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from torch import fx


def clone_graph_module(source: fx.GraphModule) -> fx.GraphModule:
    """Clone an FX graph module with its registered state.

    The clone preserves shared Parameter and buffer object, without sharing
    those objects with ``source``. But, FX node metadata are copied shallowly;
    their annotated values must remain read-only.

    Args:
        source: FX graph module to clone.

    Returns:
        The cloned graph module.
    """
    # fx.GraphModule deepcopy rebuilds the root module without pre-hooks.
    # Use share memo to avoid repeatedly copying the same objects.
    # TODO(jiangjiawei1103): Think about if capture really needs forward pre-hooks.
    memo: dict[int, Any] = {}
    cloned = deepcopy(source, memo)
    cloned._forward_pre_hooks = deepcopy(source._forward_pre_hooks, memo)
    cloned._forward_pre_hooks_with_kwargs = deepcopy(source._forward_pre_hooks_with_kwargs, memo)

    # PyTorch 2.11 GraphModule deepcopy re-registers get_attr buffers as persistent.
    # TODO(jiangjiawei1103): Remove this after upgrading to PyTorch with buffer persistence fix.
    for path, module in cloned.named_modules():
        module._non_persistent_buffers_set = source.get_submodule(path)._non_persistent_buffers_set.copy()
    return cloned
