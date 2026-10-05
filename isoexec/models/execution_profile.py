"""Explicit execution modes delegated to the checkpoint dialect's model owner."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import importlib
from typing import Any


@dataclass(frozen=True)
class ExecutionProfile:
    text_only: bool = True
    mtp: bool = False

    def __post_init__(self) -> None:
        if type(self.text_only) is not bool or type(self.mtp) is not bool:
            raise TypeError("Execution profile fields must be bool")


def execution_config(folder: str, raw: Mapping[str, Any], profile: ExecutionProfile | None) -> dict[str, Any]:
    """Project a private copy using the selected model package's callback.

    The dispatcher has no knowledge of checkpoint field names. Omitting the
    profile preserves the original schema/component construction contract.
    """
    private = deepcopy(dict(raw))
    if profile is None:
        return private
    module = importlib.import_module(folder)
    callback = getattr(module, "execution_config_from_hf", None)
    if not callable(callback):
        raise ValueError(f"{folder}: explicit execution profiles require execution_config_from_hf(raw, profile)")
    projected = callback(private, profile)
    if not isinstance(projected, Mapping) or any(not isinstance(key, str) for key in projected):
        raise TypeError(f"{folder}: execution_config_from_hf must return a mapping with string keys")
    return deepcopy(dict(projected))


__all__ = ["ExecutionProfile", "execution_config"]
