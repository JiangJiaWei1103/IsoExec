"""Bind a referenced stateful op without inspecting model metadata."""

from collections.abc import Callable

from torch import nn

from isoexec.state.contract import StateRef
from isoexec.state.validation import ContractError


def bind_stateful_op(
    model: nn.Module,
    ref: StateRef,
    fn: Callable[..., object],
) -> None:
    """Position the module and bind the host-built stateful op callable."""
    if not isinstance(model, nn.Module):
        raise ContractError("bind_stateful_op requires an nn.Module")
    if not isinstance(ref, StateRef):
        raise ContractError("bind_stateful_op requires a StateRef")
    context = f"module_path {ref.module_path!r}, op_id {ref.op_id!r}"
    if not callable(fn):
        raise ContractError(f"{context}: stateful op binding must be callable")

    try:
        module = model.get_submodule(ref.module_path)
    except AttributeError as exc:
        raise ContractError(f"{context}: module_path no longer resolves") from exc

    declared_op_id = getattr(module, "stateful_op_id", None)
    if declared_op_id != ref.op_id:
        raise ContractError(f"{context}: module declares stateful_op_id {declared_op_id!r}")

    bind = getattr(module, "bind_stateful_op", None)
    if not callable(bind):
        raise ContractError(f"{context}: module must provide callable bind_stateful_op(op_id, fn)")
    try:
        bind(ref.op_id, fn)
    except ContractError as exc:
        raise ContractError(f"{context}: {exc}") from exc
