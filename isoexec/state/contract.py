"""Portable state declarations and module references."""

from dataclasses import dataclass
from typing import Literal

from isoexec.schema import ShardAxis


@dataclass(frozen=True)
class StateSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    shard: ShardAxis
    granularity: Literal["per_token", "per_request"]
    tokens_per_entry: int | None = None
    retention: Literal["full_history", "sliding_window"] | None = None
    window_tokens: int | None = None


@dataclass(frozen=True)
class StateDecl:
    state_id: str
    specs: tuple[StateSpec, ...]


@dataclass(frozen=True)
class StateRef:
    module_path: str
    op_id: str
    state_id: str


@dataclass(frozen=True)
class ModelContract:
    """The model's portable state declarations and references."""

    state_decls: tuple[StateDecl, ...]
    state_refs: tuple[StateRef, ...]
