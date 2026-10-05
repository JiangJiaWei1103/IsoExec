"""Localize meta parameters while preserving the model's aliases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import torch
from torch import nn

from isoexec.schema import ShardError


class LocalTensorSpec(Protocol):
    """Shape facts needed by storage allocation, independent of the planner."""

    @property
    def full_shape(self) -> tuple[int, ...]: ...

    @property
    def local_shape(self) -> tuple[int, ...]: ...


def parameter_owner(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    mod_path, _, attr = name.rpartition(".")
    return (model.get_submodule(mod_path) if mod_path else model), attr


def localize_parameters(model: nn.Module, plan: Mapping[str, LocalTensorSpec]) -> dict[str, str]:
    """Create owner parameters once and detach aliases before ``to_empty``.

    ``to_empty`` materializes parameters independently, which would make
    owner-only checkpoints incorrectly require shared parameters.
    """
    params = dict(model.named_parameters())
    paths_by_parameter_id: dict[int, list[str]] = {}
    for path, parameter in model.named_parameters(remove_duplicate=False):
        paths_by_parameter_id.setdefault(id(parameter), []).append(path)
    aliases: dict[str, str] = {}
    unknown = sorted(set(params) - set(plan))
    if unknown:
        raise ShardError(f"parameters without a ShardAxis in the plan: {unknown[:5]}")
    for name, parameter in params.items():
        spec = plan[name]
        if tuple(parameter.shape) != spec.full_shape:
            raise ShardError(
                f"{name}: parameter shape {tuple(parameter.shape)} != logical {spec.full_shape} (already sharded?)"
            )
        if parameter.device.type != "meta":
            raise ShardError(f"{name}: shard() takes a META-constructed model, got device {parameter.device}")
        local = nn.Parameter(
            torch.empty(spec.local_shape, dtype=parameter.dtype, device="meta"),
            requires_grad=parameter.requires_grad,
        )
        owner, attr = parameter_owner(model, name)
        owner._parameters[attr] = local
        for path in paths_by_parameter_id[id(parameter)]:
            if path == name:
                continue
            alias_owner, alias_attr = parameter_owner(model, path)
            alias_owner._parameters[alias_attr] = None
            aliases[path] = name
    return aliases
