"""``SequenceContext`` construction and the pytree registration ``common/`` needs.

There is no execution context: the model's ops come from an ``OpTable`` (``bindings.py``) and its
aux output from the ``dict | None`` the caller threads through ``Stack.forward`` (``want = aux is
not None`` -- case-conditional OUTPUT COLLECTION, never a numerics fork: a layer always computes the
same tensors, the flag only decides whether a ``[T, E]`` router score table is kept).

``max_q`` is a REQUIRED argument, not a fallback: every host already knows the longest query on the
host side (vLLM's ``max_query_len``, SGLang's ``StepFacts``, a trainer's own packing), and deriving
it here would be a device sync the model then pays once per attention layer.

``register_pytrees()`` is re-exported here so ``common/`` has one explicit place to call it.
"""

from __future__ import annotations

import torch

from ..schema import SequenceContext, register_pytrees


def make_sequence_context(
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_q: int,
    max_kv: int | None = None,
    input_ids: torch.Tensor | None = None,
) -> SequenceContext:
    """A ``SequenceContext`` for a packed (thd) batch. ``positions`` is ``[T]`` int64 (or ``[3, T]``
    under MRoPE), ``cu_seqlens`` is ``[R+1]`` int32 (the trainer's packing == engine prefill)."""
    if positions.dim() not in (1, 2):
        raise ValueError(f"positions must be [T] or [3, T], got {tuple(positions.shape)}")
    if positions.dim() == 2 and positions.shape[0] != 3:
        raise ValueError(f"2-D positions are the three MRoPE rows [3, T], got {tuple(positions.shape)}")
    if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
        raise ValueError(f"cu_seqlens must be [R+1] with R >= 1, got {tuple(cu_seqlens.shape)}")
    if int(max_q) < 1:
        raise ValueError(f"max_q must be a positive host int, got {max_q!r}")
    if max_kv is not None and int(max_kv) < int(max_q):
        raise ValueError(f"max_kv {max_kv} is below max_q {max_q}")
    return SequenceContext(
        positions=positions,
        cu_seqlens=cu_seqlens,
        max_q=int(max_q),
        max_kv=None if max_kv is None else int(max_kv),
        input_ids=input_ids,
    )


def num_tokens(seq: SequenceContext) -> int:
    return int(seq.positions.shape[-1])


__all__ = ["make_sequence_context", "num_tokens", "register_pytrees"]
