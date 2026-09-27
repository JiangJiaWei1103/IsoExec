"""Shared text-position construction for packed batches from token tensors or sequence boundaries.
Build positions on CPU and transfer once so hosts agree on per-sequence rotary coordinates
without per-layer launches.
"""

from __future__ import annotations

import torch


def _positions_for_lengths(lengths, device) -> torch.Tensor:
    # Packed positions retain the original CPU construction and one transfer to the input device.
    pieces = [torch.arange(n, dtype=torch.int64, device="cpu") for n in lengths]
    if not pieces:
        return torch.empty((0,), dtype=torch.int64, device=device)
    positions = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return positions.to(device=device)


def positions_fn(token_ids, grid_thw=None) -> torch.Tensor:
    """Pure text positions, flattened in sequence order; input token values are unchanged."""
    if grid_thw is not None:
        raise ValueError("grid_thw: visual token markers are not declared; pass explicit [3,T] SequenceContext.positions")
    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim not in (1, 2):
            raise ValueError(f"token_ids: expected one or two dimensions, got {token_ids.ndim}")
        lengths = (token_ids.numel(),) if token_ids.ndim == 1 else (token_ids.shape[1],) * token_ids.shape[0]
        return _positions_for_lengths(lengths, token_ids.device)
    if not isinstance(token_ids, (tuple, list)) or not token_ids:
        raise ValueError("token_ids: expected a tensor or a non-empty sequence of packed tensor segments")
    if any(not isinstance(ids, torch.Tensor) or ids.ndim != 1 for ids in token_ids):
        raise ValueError("token_ids: packed segments must be one-dimensional tensors")
    device = token_ids[0].device
    if any(ids.device != device for ids in token_ids):
        raise ValueError("token_ids: packed segments must share a device")
    return _positions_for_lengths((ids.numel() for ids in token_ids), device)


def positions_for_packed(position_fn, token_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Use the public pure function with explicit segments from this batch's sequence context."""
    cu = cu_seqlens.to(device="cpu").tolist()
    if not cu or cu[0] != 0 or cu[-1] != token_ids.numel() or any(b < a for a, b in zip(cu, cu[1:])):
        raise ValueError("cu_seqlens: expected nondecreasing offsets from zero through token_ids.numel()")
    lengths = [b - a for a, b in zip(cu, cu[1:])]
    return position_fn(token_ids.split(lengths))


def positions_from_cu_seqlens(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Packed host adapter when sequence boundaries are available before token tensors."""
    cu = cu_seqlens.to(device="cpu").tolist()
    return _positions_for_lengths((b - a for a, b in zip(cu, cu[1:])), cu_seqlens.device)


__all__ = ["positions_fn", "positions_for_packed", "positions_from_cu_seqlens"]
