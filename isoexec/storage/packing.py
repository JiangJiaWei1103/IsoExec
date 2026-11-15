"""Allocate packed storage, and attach model-local packing hooks after parameter materialization."""

from __future__ import annotations

from typing import Any, Callable, cast

import torch
from torch import nn


def allocate_packed_storage(model: nn.Module, device: torch.device) -> list[nn.Parameter]:
    """Allocate the parameters packing takes over inside their packed buffers; returns those parameters.

    Covers each MoE layer's experts and each projection site whose roles are known before binding.
    Every parameter of ``model`` must be meta. The caller allocates the remaining tensors and keeps
    the returned ones (``allocate_tensors(..., keep=...)``). A member allocated on its own and packed
    afterwards is freed by the pack, and the allocator segment it shared with a tensor that stays
    cannot go back to the device.
    """
    from isoexec.ops.mm.packed_proj import materialize_meta_proj
    from isoexec.ops.moe import materialize_meta_experts

    cast(Callable[[nn.Module, torch.device], int], materialize_meta_experts)(model, device)
    materialize_meta_proj(model, device)
    return [parameter for parameter in model.parameters() if not parameter.is_meta]


def attach_packed_experts(model: nn.Module) -> Any:
    from isoexec.ops.moe import attach

    return cast(Callable[[nn.Module], Any], attach)(model)


def attach_packed_proj(model: nn.Module) -> Any:
    """Attach column-parallel projection packing hooks before the first forward."""
    from isoexec.ops.mm.packed_proj import attach

    return attach(model)


def refresh_packed_storage(model: nn.Module) -> None:
    """Refresh only packing owned by this tree at a quiescent update boundary."""
    from isoexec.ops.moe import param_storage

    param_storage.refresh_packed_for(model)


def prepare_packed_storage(model: nn.Module) -> None:
    """Finish owner-local lazy packing before recording native storage identity.

    Providers retain their foreign-storage fallback after DDP takes ownership.
    Call this outside forwards and CUDA graph capture, after host storage wrapping.
    """
    from isoexec.ops.moe import param_storage

    param_storage.prepare_packed_for(model)


def release_packing_to_storage_owner(model: nn.Module) -> None:
    """Retire this owner's packing aliases before native DDP/FSDP wrapping.

    Providers keep their own unpacking mechanics. Resolve experts through the
    existing architecture facade; do not select an accelerator in the adapter.
    The caller must hold the owner's quiescent storage-update boundary.
    """
    from isoexec.ops.mm.packed_proj import release_to_storage_owner as release_projections
    from isoexec.ops.moe import release_to_storage_owner as release_experts

    release_projections(model)
    cast(Callable[[nn.Module], None], release_experts)(model)
