"""``SequenceContext``: what every host hands the model about the packed (thd) batch it is running
(design 00 section 2.4).

One type, five fields, and a field exists only when a shipped model or a shipped kernel reads it.
The trainer's packing IS the engine's prefill -- there is no ``[B]`` exclusive scan and no per-host
variant -- so a trainer host, a vLLM host and an SGLang host each build the same object out of facts
they already have.

Import-time rule (lint L2): stdlib only. Tensor-typed fields are forward-reference strings, and
``register_pytrees()`` (the torch pytree registration ``common/`` needs for checkpoint spans) is an
explicit call, never an import side effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type-level only; importing this module never touches torch
    from torch import Tensor


@dataclass(eq=False)  # eq=False: tensor fields; registered as a pytree by register_pytrees()
class SequenceContext:
    """The packed batch.

    ``positions`` is ``[T]`` int64, or ``[3, T]`` under MRoPE (the three rows coincide for text).
    ``cu_seqlens`` is ``[R+1]`` int32.

    ``max_q`` is the longest query in the batch and ``max_kv`` the longest key sequence over the
    paged cache. Both are HOST ints the caller already knows: recovering them from the tensors would
    be a device sync per attention layer per forward. ``max_kv`` may be an upper bound, so no kernel
    schedule may depend on it.

    ``rope_freqs`` is the forward's rope angle table -- ``[T, rotary_dim/2]`` fp32, the half-angles
    ``rope.apply`` is handed (``common/rope.py::rotary_freqs``). It is a pure function of
    ``(positions, rope_theta, rotary_dim)``, every attention row of a shipped model wants the SAME
    one, and rebuilding it per row costs 8 launches on the trainer and 15 on the engine -- so it is
    computed once and carried here rather than recomputed at each row. A HOST LEAVES IT None: it is
    filled in ``Stack.forward`` before the layer loop (and, for a host that drives the layer loop
    itself -- the Megatron and FSDP2 stage modules do -- by the first ``Attention.forward``), through
    the one helper ``common/rope.py::ensure_rope_freqs``.

    ``rope_cos_sin`` has no writer: no bound ``rope.apply`` derives a second table. It stays until its
    removal from this pytree can be checked against CUDA-graph capture on the engine.

    Those two are the ONLY fields this model mutates; each is written at most once per context, and a
    context is built fresh per forward on every host, so nothing can be served a previous forward's
    angles. Nothing anywhere caches per-forward rope state off the context -- no attribute on a
    tensor, no module-level entry (design 00 section 2.2).
    """

    positions: "Tensor"
    cu_seqlens: "Tensor"
    max_q: int
    max_kv: "int | None" = None
    input_ids: "Tensor | None" = None  # token-conditioned layers (hash routing)
    rope_freqs: "Tensor | None" = None  # filled per forward; see the class docstring
    rope_cos_sin: "tuple[Tensor, Tensor] | None" = None  # the fused kernel's form of rope_freqs


def make_sequence_context(
    positions: "Tensor",
    cu_seqlens: "Tensor",
    *,
    max_q: int,
    max_kv: "int | None" = None,
    input_ids: "Tensor | None" = None,
) -> SequenceContext:
    """A checked :class:`SequenceContext` for a packed (thd) batch: ``positions`` is ``[T]`` int64
    (or ``[3, T]`` under MRoPE) and ``cu_seqlens`` is ``[R+1]`` int32 -- the trainer's packing IS the
    engine's prefill.

    The constructor a host calls, beside the record it builds, because every one of the refusals
    below is about the record's own invariants rather than about any host's batching. ``max_q`` is a
    REQUIRED argument and not a fallback: every host already knows the longest query on the host side
    (vLLM's ``max_query_len``, SGLang's ``StepFacts``, a trainer's own packing), and deriving it here
    would be a device sync the model then pays once per attention layer.

    Nothing here touches torch: the checks read ``.dim()`` and ``.numel()`` off whatever the caller
    hands in, so this module keeps ``schema/``'s stdlib-only import rule.
    """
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
    """``T``: the packed token count, read off the positions row."""
    return int(seq.positions.shape[-1])


_PYTREES_REGISTERED = False


def register_pytrees() -> None:
    """Register ``SequenceContext`` as a torch pytree (flatten = field values, spec = field names).
    Called explicitly by a host that needs it; importing this module never touches torch."""
    global _PYTREES_REGISTERED
    if _PYTREES_REGISTERED:
        return
    import dataclasses

    import torch.utils._pytree as pytree

    names = tuple(f.name for f in dataclasses.fields(SequenceContext))

    def _flatten(ctx):
        return [getattr(ctx, n) for n in names], names

    def _unflatten(values, context):
        return SequenceContext(**dict(zip(context, values)))

    if SequenceContext not in getattr(pytree, "SUPPORTED_NODES", {}):
        pytree.register_pytree_node(SequenceContext, _flatten, _unflatten)
    _PYTREES_REGISTERED = True


__all__ = ["SequenceContext", "make_sequence_context", "num_tokens", "register_pytrees"]
