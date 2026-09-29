"""Portable declarations assembled for one authored model."""

from __future__ import annotations

from dataclasses import dataclass

from isoexec.state.contract import StateDecl, StateRef


@dataclass(frozen=True)
class ModelContract:
    """The model's portable state declarations and references."""

    state_decls: tuple[StateDecl, ...]
    state_refs: tuple[StateRef, ...]


__all__ = ["ModelContract"]
