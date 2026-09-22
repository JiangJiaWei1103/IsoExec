"""Bind registered operators to model operations and record their numerical settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from ..schema import REGION_IDS


class UnboundOpError(KeyError):
    """A module's op id has no binding in the table (and is not subsumed by a neighbour)."""


#: Column-parallel inputs use identity forward and a fixed-tree TP gradient sum.
TP_COPY = "collectives.tp_copy"
#: Reassemble split activation columns in rank order.
ALL_GATHER = "collectives.all_gather"
#: Gather context-parallel tokens; backward restores local order and sums CP contributions.
CP_GATHER = "collectives.cp_gather"


def identity(x: Any) -> Any:
    """The callable a per-module wire holds when the placement needs no movement."""
    return x


@dataclass(frozen=True)
class OpBinding:
    fn: Callable[..., Any]
    impl_id: str
    subsumes: tuple[str, ...] = ()
    pins: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"OpBinding.fn for impl {self.impl_id!r} is not callable")
        bad = [s for s in self.subsumes if s not in REGION_IDS]
        if bad:
            raise ValueError(f"OpBinding {self.impl_id!r} subsumes unknown region id(s) {bad}")


class OpTable:
    """op id -> OpBinding. Keys must be REGION_IDS members; a binding's ``subsumes`` ids must not
    themselves be bound (single ownership)."""

    def __init__(self, entries: Mapping[str, OpBinding] | Iterable[tuple[str, OpBinding]] = ()) -> None:
        items = dict(entries.items() if isinstance(entries, Mapping) else entries)
        bad = sorted(k for k in items if k not in REGION_IDS)
        if bad:
            raise ValueError(f"OpTable keys outside REGION_IDS: {bad}")
        for k, b in items.items():
            if not isinstance(b, OpBinding):
                raise TypeError(f"OpTable[{k!r}] must be an OpBinding, got {type(b).__name__}")
            for s in b.subsumes:
                if s in items:
                    raise ValueError(
                        f"OpTable: {k!r} ({b.impl_id}) subsumes {s!r} but {s!r} is also bound to "
                        f"{items[s].impl_id!r}; a stage has exactly one owner"
                    )
        self._entries: dict[str, OpBinding] = items

    def __contains__(self, op_id: str) -> bool:
        return op_id in self._entries

    def __getitem__(self, op_id: str) -> OpBinding:
        try:
            return self._entries[op_id]
        except KeyError:
            raise UnboundOpError(f"no binding for op id {op_id!r}") from None

    def get(self, op_id: str) -> OpBinding | None:
        return self._entries.get(op_id)

    def op_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def with_entries(self, extra: Mapping[str, OpBinding]) -> "OpTable":
        merged = dict(self._entries)
        merged.update(extra)
        return OpTable(merged)

    def describe(self) -> dict[str, dict[str, Any]]:
        """Describe the binding and its registered equivalence class; no digest inputs change."""
        from ..core.registry_build import build_registry

        registry = build_registry(strict=True)
        out = {}
        for op_id, binding in sorted(self._entries.items()):
            spec = registry.get_op(op_id).impls.get(binding.impl_id) if registry.has_op(op_id) else None
            twin = (spec.twin_class or f"{op_id}:{spec.impl_id}") if spec is not None else None
            out[op_id] = {
                "impl_id": binding.impl_id,
                "subsumes": list(binding.subsumes),
                "pins": dict(binding.pins),
                "twin_class": twin,
            }
        return out


def require(table: OpTable, op_id: str, site: str) -> Callable[..., Any]:
    """The callable bound to ``op_id``, or ``UnboundOpError`` naming the ``site`` (instance FQN plus
    the stage it plays) that needs it."""
    if op_id not in table:
        raise UnboundOpError(f"{site}: op id {op_id!r} has no binding (bound: {table.op_ids()})")
    return table[op_id].fn


__all__ = ["ALL_GATHER", "TP_COPY", "OpBinding", "OpTable", "UnboundOpError", "identity", "require"]
