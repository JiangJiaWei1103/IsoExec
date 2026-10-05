"""Exact functional-operation rules and token-axis geometry validation."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import operator
from types import MappingProxyType
from typing import Any, cast

import torch
from torch import fx

from isoexec.schema import ShardError
from .dataflow import equal_dimension, tensor_nodes, tensor_shape
from .export_normalize import _checked_output


class FunctionalAction(Enum):
    COPY = "copy"
    POINTWISE = "pointwise"
    RESHAPE = "reshape"


@dataclass(frozen=True)
class FunctionalEffect:
    action: FunctionalAction = FunctionalAction.COPY
    scatter_inputs: tuple[str, ...] = ()
    reshape_source: str | None = None


RESHAPE_OPS = frozenset({torch.ops.aten.view.default, torch.ops.aten.reshape.default,
                         torch.ops.aten._unsafe_view.default})
METADATA_OPS = frozenset({torch.ops.aten.sym_size.int, torch.ops.aten.sym_stride.int,
                         torch.ops.aten.sym_numel.default})


def _error(node: fx.Node, reason: str) -> ShardError:
    return ShardError(f"{node.name} ({node.target}): {reason}; source={node.stack_trace or '<unknown>'}. "
                      "Use an existing component or a supported token-wise operation")


def _output_tokens(node: fx.Node, reference: fx.Node) -> None:
    shape, output = tensor_shape(reference), tensor_shape(node)
    axis = _token_axis(reference)
    if not shape or not output or axis >= len(output) or not equal_dimension(output[axis], shape[axis]):
        raise _error(node, f"operation does not preserve the native token dimension at axis {axis}")


def _token_axis(node: fx.Node) -> int:
    axis = node.meta.get("isoexec_context_token_axis")
    return axis if type(axis) is int else 0


def _pointwise(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    inputs = tensor_nodes((node.args, node.kwargs))
    reference = tensor_shape(partitioned[0])
    output = tensor_shape(node)
    assert reference is not None
    axis = _token_axis(partitioned[0])
    _output_tokens(node, partitioned[0])
    # Broadcasting must not insert axes before the token axis. A tag alone does
    # not prove this: [T,H] + [1,T,H] moves tokens to axis 1.
    if output is None or any(_token_axis(source) != axis or tensor_shape(source) is None or len(tensor_shape(source) or ()) != len(output)
                             for source in partitioned):
        raise _error(node, "pointwise broadcasting moves the token axis")
    scatter = []
    for source in inputs:
        shape = tensor_shape(source)
        assert shape is not None
        if source in sequenced or len(shape) < len(reference) or (shape and shape[axis] == 1):
            continue
        if len(shape) == len(reference) and equal_dimension(shape[axis], reference[axis]):
            if sequenced:
                scatter.append(source.name)
        else:
            raise _error(node, "pointwise operands have incompatible token ownership")
    return FunctionalEffect(FunctionalAction.POINTWISE if sequenced else FunctionalAction.COPY, tuple(scatter))


def _reshape(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    _output_tokens(node, partitioned[0])
    source, output = tensor_shape(partitioned[0]), tensor_shape(node)
    axis = _token_axis(partitioned[0])
    assert source is not None and output is not None
    if any(not equal_dimension(left, right) for left, right in zip(source[:axis], output[:axis], strict=True)):
        raise _error(node, "reshape changes dimensions preceding the native token axis")
    return FunctionalEffect(FunctionalAction.RESHAPE if sequenced else FunctionalAction.COPY,
                            reshape_source=sequenced[0].name if sequenced else None)


def _transpose(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    shape = tensor_shape(partitioned[0])
    assert shape is not None
    args = cast(tuple[Any, ...], node.args)
    if _token_axis(partitioned[0]) in (int(args[1]) % len(shape), int(args[2]) % len(shape)):
        raise _error(node, "transpose moves the token axis")
    _output_tokens(node, partitioned[0])
    return FunctionalEffect()


def _permute(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    dims = cast(Sequence[int], node.args[1])
    axis = _token_axis(partitioned[0])
    if len(dims) <= axis or dims[axis] != axis:
        raise _error(node, "permute moves the token axis")
    _output_tokens(node, partitioned[0])
    return FunctionalEffect()


def _slice(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    shape = tensor_shape(partitioned[0])
    assert shape is not None
    if int(cast(Any, node.args[1])) % len(shape) == _token_axis(partitioned[0]):
        raise _error(node, "slicing the token axis needs an explicit native layout contract")
    _output_tokens(node, partitioned[0])
    return FunctionalEffect()


def _reduction(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    shape = tensor_shape(partitioned[0])
    assert shape is not None
    schema = getattr(node.target, "_schema", None)
    dimensions = None
    if schema is not None:
        for index, argument in enumerate(schema.arguments):
            if argument.name in ("dim", "dims"):
                dimensions = node.kwargs.get(argument.name, node.args[index] if index < len(node.args) else None)
                break
    if isinstance(dimensions, int):
        dimensions = (dimensions,)
    if not isinstance(dimensions, (list, tuple)) or not dimensions or any(
            not isinstance(dimension, int) or dimension % len(shape) == _token_axis(partitioned[0]) for dimension in dimensions):
        raise _error(node, "reduction over tokens needs an explicit native collective")
    output = tensor_shape(node)
    admitted_dimensions = cast(Sequence[int], dimensions)
    if output is not None and len(output) < len(shape) and any(
            dimension % len(shape) < _token_axis(partitioned[0]) for dimension in admitted_dimensions):
        raise _error(node, "reduction moves the native token axis")
    _output_tokens(node, partitioned[0])
    return FunctionalEffect()


def _unsqueeze(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    shape = tensor_shape(partitioned[0])
    assert shape is not None
    if int(cast(Any, node.args[1])) % (len(shape) + 1) <= _token_axis(partitioned[0]):
        raise _error(node, "unsqueeze moves the native token axis")
    _output_tokens(node, partitioned[0])
    return FunctionalEffect()


def _preserve(node: fx.Node, partitioned: Sequence[fx.Node], sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    _output_tokens(node, partitioned[0])
    return FunctionalEffect()


_EXACT_RULES = MappingProxyType({
    **{op: _reshape for op in RESHAPE_OPS},
    torch.ops.aten.transpose.int: _transpose,
    torch.ops.aten.permute.default: _permute,
    torch.ops.aten.slice.Tensor: _slice,
    torch.ops.aten._to_copy.default: _pointwise,
    torch.ops.aten.full_like.default: _pointwise,
    torch.ops.aten.detach.default: _preserve,
    torch.ops.aten.detach_copy.default: _preserve,
    torch.ops.aten.unsqueeze.default: _unsqueeze,
    torch.ops.aten._softmax.default: _reduction,
    torch.ops.aten._log_softmax.default: _reduction,
    torch.ops.aten.softmax.int: _reduction,
    torch.ops.aten.log_softmax.int: _reduction,
})


def functional_effect(node: fx.Node, partitioned: Sequence[fx.Node],
                      sequenced: Sequence[fx.Node]) -> FunctionalEffect:
    if not partitioned:
        return FunctionalEffect()
    if node.target is _checked_output or node.target in METADATA_OPS:
        return FunctionalEffect()
    if node.target in (getattr, operator.getitem):
        if node.target is not getattr and isinstance(node.args[0], fx.Node) and tensor_shape(node.args[0]) is not None:
            raise _error(node, "Tensor indexing needs an explicit token-layout rule")
        return FunctionalEffect()
    tags = getattr(node.target, "tags", ())
    if torch.Tag.nondeterministic_seeded in tags:
        raise _error(node, "stochastic work needs an explicit native RNG contract")
    rule = _EXACT_RULES.get(cast(Any, node.target))
    if rule is not None:
        return rule(node, partitioned, sequenced)
    if torch.Tag.pointwise in tags:
        return _pointwise(node, partitioned, sequenced)
    if torch.Tag.reduction in tags:
        return _reduction(node, partitioned, sequenced)
    raise _error(node, "operation has no admitted native token-layout rule")
