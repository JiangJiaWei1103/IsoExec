"""Text positions for a packed (thd) batch: the one derivation every host shares.

A ``SequenceContext`` carries ``positions`` because no host may re-derive them per layer, and the
three spellings below are the three shapes a caller already holds when it builds one: a token
tensor (:func:`positions_fn`), a token tensor plus this batch's ``cu_seqlens``
(:func:`positions_for_packed`), or the boundaries alone, before any token tensor exists
(:func:`positions_from_cu_seqlens` -- what a Megatron stage has, since mcore hands it
``PackedSeqParams`` and the ids arrive separately).

All three fold to the same private helper, which is the point: the trainer's packing IS the engine's
prefill, so two hosts that disagreed about where sequence 2 starts would disagree about every rotary
angle after it. Positions are built on CPU and moved once, because an ``arange`` per sequence on the
device is a launch per sequence for numbers the host already knows.

It sits in ``runtimes/`` rather than in ``schema/`` beside :class:`~isoexec.schema.SequenceContext`
only because it needs torch and that module is stdlib-only at import; and in ``runtimes/`` rather
than in any one host because all of them call it. It was a method on the retired ``common.Stack``
and three free functions beside it, which made a host ask the MODEL where its sequences began -- a
question the model has no way to answer that the caller did not already tell it.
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
