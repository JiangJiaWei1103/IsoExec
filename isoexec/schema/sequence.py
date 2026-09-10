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

    ``rope_cos_sin`` is the same table one step further down, in the form the FUSED engine kernel
    consumes: the ``(cos, sin)`` pair of ``cat((rope_freqs, rope_freqs), -1)`` widened to megatron's
    ``[T, 1, 1, rotary_dim]`` bshd layout and rounded to the model dtype
    (``ops/rope/rope_fused.py::cos_sin_bshd``). It is filled by the FIRST fused ``rope.apply`` call of
    the forward and read by the rest -- and only by them: the eager twin computes cos/sin inside the
    vendored mcore function, so filling this on a trainer forward would be seven launches nothing
    reads. A host leaves it None, exactly like ``rope_freqs``.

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


_PYTREES_REGISTERED = False


def register_pytrees() -> None:
    """Register ``SequenceContext`` as a torch pytree (flatten = field values, spec = field names).
    Called by ``common/`` at model construction; importing this module never touches torch."""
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


__all__ = ["SequenceContext", "register_pytrees"]
