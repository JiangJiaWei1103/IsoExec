"""Canonical authoring metadata for stateful attention invocations."""

from dataclasses import dataclass

from .model import MLA, Attn


@dataclass(frozen=True, kw_only=True)
class GQAMetadata(Attn):
    scale: float


@dataclass(frozen=True, kw_only=True)
class MLAMetadata(MLA):
    scale: float


__all__ = ["GQAMetadata", "MLAMetadata"]
