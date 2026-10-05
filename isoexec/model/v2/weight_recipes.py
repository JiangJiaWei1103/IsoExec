"""Author-defined checkpoint reads and transforms for one logical local shard."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

import torch

from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import torch_dtype
from isoexec.storage import CheckpointStore

SourceShapes = Mapping[str, tuple[int, ...]]
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def validate_source_dtypes(store: CheckpointStore, keys: Sequence[str]) -> None:
    """Reject encoded checkpoint storage from metadata, before any model write.

    Ordinary floating casts remain supported. Raw FP8/integer
    codes require a separately qualified dequantization contract; an arbitrary
    transform followed by a destination cast cannot establish that contract.
    """
    for key in keys:
        dtype = store.dtype(key)
        if dtype not in (*_FLOAT_DTYPES, torch.float64, "BF16", "F16", "F32", "F64"):
            raise ValueError(f"{key}: checkpoint encoded storage {dtype} is unsupported; V2 requires ordinary "
                             "floating sources before transforms and does not admit raw quantized codes")


@dataclass(frozen=True)
class SourceSlice:
    """A contiguous rectangular read from a declared checkpoint source."""

    key: str
    index: tuple[slice, ...]


@dataclass(frozen=True)
class WeightRecipe:
    """Map source shapes and a LocalSpec to owned inputs, then one local Tensor.

    ``sources`` declares complete checkpoint dependencies for key coverage.
    ``read_plan`` sees metadata only. ``build_local`` receives private CPU
    tensors for exactly those reads, in order, and may mutate their storage.
    These callables remain in the installed author package, like WeightRef.
    """

    sources: tuple[str, ...]
    read_plan: Callable[[LocalSpec, SourceShapes], tuple[SourceSlice, ...]]
    build_local: Callable[[tuple[torch.Tensor, ...], LocalSpec], torch.Tensor]

    def __post_init__(self) -> None:
        if (not isinstance(self.sources, tuple) or not self.sources
                or any(not isinstance(key, str) or not key for key in self.sources)
                or len(self.sources) != len(set(self.sources))):
            raise ValueError("WeightRecipe sources must be nonempty, unique checkpoint keys")
        if not callable(self.read_plan) or not callable(self.build_local):
            raise ValueError("WeightRecipe requires callable read_plan and build_local")


def materialize_recipe(recipe: WeightRecipe, store: CheckpointStore, spec: LocalSpec) -> torch.Tensor:
    """Validate all planned reads before reading; isolate even .data/view writes."""
    # A native loader can enter torch.device("cuda"). Safetensors indexing
    # honors that ambient factory context even with safe_open(device="cpu").
    # Keep reads, private copies and author callbacks on their CPU contract.
    with torch.device("cpu"):
        return _materialize_recipe_cpu(recipe, store, spec)


def _materialize_recipe_cpu(recipe: WeightRecipe, store: CheckpointStore, spec: LocalSpec) -> torch.Tensor:
    if torch_dtype(spec.dtype) not in _FLOAT_DTYPES:
        raise ValueError("WeightRecipe requires ordinary BF16/FP16/FP32 destination storage")
    shapes = MappingProxyType({key: store.shape(key) for key in recipe.sources})
    plan = recipe.read_plan(spec, shapes)
    if not isinstance(plan, tuple) or (not plan and prod(spec.local_shape) != 0):
        raise ValueError("WeightRecipe read_plan must return explicit SourceSlice reads for a nonempty shard")
    for part in plan:
        if (not isinstance(part, SourceSlice) or not isinstance(part.key, str) or part.key not in shapes
                or not isinstance(part.index, tuple)
                or len(part.index) != len(shapes[part.key])):
            raise ValueError("WeightRecipe read has an undeclared source or wrong index rank")
        for dimension, index in zip(shapes[part.key], part.index, strict=True):
            if not isinstance(index, slice):
                raise ValueError("WeightRecipe indices must be contiguous slices")
            start = 0 if index.start is None else index.start
            stop = dimension if index.stop is None else index.stop
            if (type(start) is not int or type(stop) is not int
                    or (index.step is not None and (type(index.step) is not int or index.step != 1))
                    or not 0 <= start < stop <= dimension):
                raise ValueError("WeightRecipe reads require bounded, nonempty contiguous slices")
    validate_source_dtypes(store, recipe.sources)
    inputs = []
    for part in plan:
        value = store.reader(part.key)[part.index]
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype not in _FLOAT_DTYPES:
            metadata = ((value.device, value.dtype, tuple(value.shape)) if isinstance(value, torch.Tensor)
                        else type(value).__name__)
            raise ValueError("WeightRecipe sources require ordinary CPU BF16/FP16/FP32 tensors; "
                             f"encoded storage is unsupported; actual={metadata}")
        inputs.append(value.clone())
    result = recipe.build_local(tuple(inputs), spec)
    if (not isinstance(result, torch.Tensor) or result.device.type != "cpu" or result.dtype not in _FLOAT_DTYPES
            or tuple(result.shape) != spec.local_shape):
        raise ValueError("WeightRecipe output must be an ordinary CPU floating Tensor with the declared local shape")
    return result


def _rows(spec: LocalSpec) -> tuple[tuple[int, int], ...]:
    if not spec.full_shape or spec.dim not in (None, 0):
        raise ValueError("Row weight helpers require a nonscalar replicated or dim0-sharded destination")
    ranges = ((0, spec.full_shape[0]),) if spec.dim is None else spec.ranges
    if any(not 0 <= start <= stop <= spec.full_shape[0] for start, stop in ranges):
        raise ValueError("Row weight helpers require ranges within the full logical shape")
    return ranges


def _read(key: str, shape: tuple[int, ...], start: int, stop: int) -> SourceSlice:
    return SourceSlice(key, (slice(start, stop), *(slice(None) for _ in shape[1:])))


def _join(values: tuple[torch.Tensor, ...], spec: LocalSpec) -> torch.Tensor:
    return torch.cat(values, dim=0) if values else torch.empty(spec.local_shape, dtype=torch_dtype(spec.dtype))


def concatenate_rows(keys: tuple[str, ...]) -> WeightRecipe:
    """Concatenate N sources into one logical tensor, reading only local rows."""
    def plan(spec: LocalSpec, shapes: SourceShapes) -> tuple[SourceSlice, ...]:
        first = shapes[keys[0]]
        if not first or any(not shape or shape[1:] != first[1:] for shape in shapes.values()):
            raise ValueError("Row concatenation requires equal trailing source dimensions")
        if spec.full_shape != (sum(shapes[key][0] for key in keys), *first[1:]):
            raise ValueError("Row concatenation sources disagree with the full logical shape")
        pieces = []
        for start, stop in _rows(spec):
            offset = 0
            for key in keys:
                shape = shapes[key]
                left, right = max(start, offset), min(stop, offset + shape[0])
                if left < right:
                    pieces.append(_read(key, shape, left - offset, right - offset))
                offset += shape[0]
        return tuple(pieces)
    return WeightRecipe(keys, plan, _join)


def select_rows(key: str, *, offset: int, count: int) -> WeightRecipe:
    """Select a contiguous logical tensor from a source, reading only local rows."""
    if type(offset) is not int or type(count) is not int or offset < 0 or count < 1:
        raise ValueError("Row selection requires a nonnegative offset and positive count")
    def plan(spec: LocalSpec, shapes: SourceShapes) -> tuple[SourceSlice, ...]:
        shape = shapes[key]
        if not shape or offset + count > shape[0] or spec.full_shape != (count, *shape[1:]):
            raise ValueError("Row selection disagrees with the source or full logical shape")
        return tuple(_read(key, shape, offset + start, offset + stop) for start, stop in _rows(spec) if start < stop)
    return WeightRecipe((key,), plan, _join)


def select_interleaved_rows(key: str, *, groups: int, width: int, parts: int, part: int) -> WeightRecipe:
    """Select one member from each packed [group, part, width, ...] source group."""
    if (any(type(value) is not int for value in (groups, width, parts, part))
            or groups < 1 or width < 1 or parts < 1 or not 0 <= part < parts):
        raise ValueError("Interleaved row selection requires positive dimensions and a valid part")
    def plan(spec: LocalSpec, shapes: SourceShapes) -> tuple[SourceSlice, ...]:
        shape = shapes[key]
        if (not shape or shape[0] != groups * parts * width
                or spec.full_shape != (groups * width, *shape[1:])):
            raise ValueError("Interleaved selection disagrees with the source or full logical shape")
        pieces = []
        for start, stop in _rows(spec):
            while start < stop:
                group, inner = divmod(start, width)
                end = min(stop, (group + 1) * width)
                source_start = group * parts * width + part * width + inner
                pieces.append(_read(key, shape, source_start, source_start + end - start))
                start = end
        return tuple(pieces)
    return WeightRecipe((key,), plan, _join)


__all__ = ["SourceShapes", "SourceSlice", "WeightRecipe", "concatenate_rows", "select_rows", "select_interleaved_rows"]
