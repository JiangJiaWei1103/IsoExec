"""Resolve pipeline scalar metadata from root paths, never tensor data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import operator
from typing import Any, Literal, TYPE_CHECKING, cast

import torch
from torch import fx

if TYPE_CHECKING:
    from .partition import BoundaryValue


@dataclass(frozen=True)
class ValueSource:
    root: str
    path: tuple[tuple[Literal["attr", "item"], str | int], ...] = ()
    dimension: int | None = None

    def read(self, roots: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> Any:
        if self.root in roots:
            value = roots[self.root]
        elif self.root in tensors:
            value = tensors[self.root]
        else:
            raise ValueError(f"Pipeline metadata needs root {self.root!r}")
        for kind, key in self.path:
            value = getattr(value, str(key)) if kind == "attr" else operator.getitem(cast(Any, value), key)
        if self.dimension is not None:
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Pipeline metadata root {self.root!r} must resolve to a Tensor")
            return value.shape[self.dimension]
        if type(value) not in (int, float, bool):
            raise ValueError(f"Pipeline metadata root {self.root!r} must resolve to a Python scalar")
        return value


@dataclass(frozen=True)
class ScalarRecipe:
    """A symbolic expression plus parameter-free root metadata bindings."""

    expression: Any
    scalar_type: type[int] | type[float] | type[bool]
    bindings: tuple[tuple[Any, ValueSource], ...] = ()

    def resolve(self, roots: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> int | float | bool:
        if not self.bindings:
            return self.scalar_type(self.expression)
        result = self.expression.subs({expression: source.read(roots, tensors)
                                       for expression, source in self.bindings})
        if result.free_symbols:
            raise ValueError(f"Pipeline metadata still has unresolved symbols: {result.free_symbols}")
        return self.scalar_type(result)


def root_source(node: fx.Node) -> ValueSource | None:
    if node.op == "placeholder":
        return ValueSource(node.name)
    if node.op != "call_function" or not node.args or not isinstance(node.args[0], fx.Node):
        return None
    parent = root_source(node.args[0])
    if parent is None or len(node.args) != 2:
        return None
    key = node.args[1]
    if node.target is getattr and isinstance(key, str):
        return ValueSource(parent.root, (*parent.path, ("attr", key)))
    if node.target is operator.getitem and isinstance(key, (int, str)):
        return ValueSource(parent.root, (*parent.path, ("item", key)))
    return None


def metadata_sources(program: fx.GraphModule) -> Mapping[Any, ValueSource]:
    """Bind exported dimension/scalar expressions to original root paths."""
    sources: dict[Any, ValueSource] = {}
    for node in program.graph.nodes:
        source = root_source(node)
        if source is None:
            continue
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            for dimension, size in enumerate(value.shape):
                if isinstance(size, torch.SymInt):
                    sources.setdefault(size.node.expr, ValueSource(source.root, source.path, dimension))
        elif isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            sources.setdefault(value.node.expr, source)
    return sources


def scalar_recipe(node: fx.Node, sources: Mapping[Any, ValueSource]) -> ScalarRecipe:
    value = node.meta.get("val")
    if type(value) in (int, float, bool):
        return ScalarRecipe(value, cast(type[int] | type[float] | type[bool], type(value)))
    scalar_types = ((torch.SymInt, int), (torch.SymFloat, float), (torch.SymBool, bool))
    scalar_type = next((kind for symbolic, kind in scalar_types if isinstance(value, symbolic)), None)
    if scalar_type is None:
        raise ValueError(f"{node.name}: scalar boundary lacks exported scalar metadata")
    expression = cast(Any, value).node.expr
    # Exact compound expressions may have a direct root dimension binding too.
    if expression in sources:
        bindings = ((expression, sources[expression]),)
    else:
        bindings = tuple((symbol, sources[symbol]) for symbol in sorted(expression.free_symbols, key=str)
                         if symbol in sources)
        missing = expression.free_symbols - {symbol for symbol, _ in bindings}
        if missing:
            raise ValueError(f"{node.name}: pipeline scalar depends on symbols {sorted(map(str, missing))} "
                             "without root metadata bindings; data-dependent scalars need an explicit native contract")
    return ScalarRecipe(expression, scalar_type, bindings)


def resolve_metadata(value: BoundaryValue, roots: Mapping[str, Any],
                     tensors: Mapping[str, torch.Tensor]) -> Any:
    if value.source == "root":
        if value.name not in roots:
            raise ValueError(f"Pipeline metadata needs root {value.name!r}")
        return roots[value.name]
    if value.recipe is None:
        raise ValueError(f"{value.name}: pipeline scalar has no metadata recipe")
    return value.recipe.resolve(roots, tensors)


__all__ = ["ScalarRecipe", "ValueSource", "metadata_sources", "resolve_metadata", "root_source", "scalar_recipe"]
