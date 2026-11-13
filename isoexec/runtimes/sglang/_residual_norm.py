"""Combine an authored BF16 residual add and its SM90 RMSNorm at engine binding."""

from __future__ import annotations

import operator
import os
from types import MethodType

import torch
from torch import fx

from isoexec.nn import RMSNorm


def _forward(self, x, residual=None):
    norm = self.slots.norm
    if residual is None:
        return norm(x, self.weight, self.eps)
    # Keep the original autograd graph: the CUDA fused backward adds residual
    # gradients before narrowing, whereas the authored fork rounds them first.
    if torch.is_grad_enabled() or (self.hidden == 5120 and x.shape[0] <= 2):
        hidden = x + residual
        return norm(hidden, self.weight, self.eps), hidden
    return norm.add_rms_norm(x, residual, self.weight, self.eps)


def _same_bf16_rows(add, width):
    values = [node.meta.get("val") for node in (add, *add.args)]
    if not all(isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16
               and value.ndim == 2 and value.shape[-1] == width for value in values):
        return False
    try:
        return (values[0].is_contiguous() and all(value.shape == values[0].shape for value in values[1:]))
    except (RuntimeError, TypeError):
        return False


def fuse_add_rms_norm(body: fx.GraphModule) -> int:
    """Reuse the original norm module/parameters and preserve both fresh outputs.

    Each replaced node still calls the same registered RMSNorm site. Its first
    tuple output feeds the original norm output check; the second replaces all
    uses of the original BF16 sum. Unsupported bindings and metadata stay as-is.
    """
    if os.environ.get("ISOEXEC_SGLANG_FUSE_ADD_RMS", "1") != "1":
        return 0
    graph, count = body.graph, 0
    for node in list(graph.nodes):
        if node.op != "call_module" or len(node.args) != 1 or node.kwargs:
            continue
        norm = body.get_submodule(str(node.target))
        if (type(norm) is not RMSNorm or norm.hidden not in (2048, 5120)
                or norm._forward_hooks or norm._forward_pre_hooks
                or norm._backward_hooks or norm._backward_pre_hooks):
            continue
        current = norm.__dict__.get("forward")
        if current is not None and getattr(current, "__func__", None) is not _forward:
            continue
        bound = norm.slots.resolved().get("norm")
        if (bound is None or bound.impl != "sm90_rms_v1" or bound.version != 1
                or bound.provider != "ops.norms.norms_sm90"
                or not callable(getattr(bound.fn, "add_rms_norm", None))):
            continue
        add = node.args[0]
        if (not isinstance(add, fx.Node) or add.op != "call_function"
                or add.target not in (torch.ops.aten.add.Tensor, torch.add, operator.add)
                or add.kwargs or len(add.args) != 2 or not all(isinstance(x, fx.Node) for x in add.args)
                or not _same_bf16_rows(add, norm.hidden)):
            continue
        # Compute at the add's old position, so every prior user of the residual
        # sum remains after its producer. Preserve the add operand order.
        norm.forward = MethodType(_forward, norm)
        with graph.inserting_before(add):
            pair = graph.call_module(str(node.target), add.args)
            pair.meta = dict(node.meta)
            pair.meta["val"] = (node.meta.get("val"), add.meta.get("val"))
            normalized = graph.call_function(operator.getitem, (pair, 0))
            normalized.meta = dict(node.meta)
            hidden = graph.call_function(operator.getitem, (pair, 1))
            hidden.meta = dict(add.meta)
        node.replace_all_uses_with(normalized)
        add.replace_all_uses_with(hidden)
        graph.erase_node(node)
        graph.erase_node(add)
        count += 1
    if count:
        graph.lint()
        body.recompile()
    return count
