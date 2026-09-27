"""``Embedding``: the vocabulary-parallel input embedding.

One parameter, one op, and one seam that is easy to get wrong in a way nothing downstream notices.

``embed.lookup`` is a pure row gather: it reads a row of the table and copies it, so there is no
floating-point arithmetic in it and no rounding schedule to pin. What the placement changes is
which rows this rank HOLDS. At TP>1 the table is split by vocabulary row (``col()``), so a token
whose id falls outside this rank's range has no row here at all. The vocab-parallel wrapper handles
that by clamping the lookup into range on every rank, gathering the ``tp`` candidate rows, and
SELECTING the one from the owning shard -- a byte movement, not a reduction. Its adjoint masks:
each token's embedding row has exactly one owner, so the gradient reaching a non-owner is zero and
summing the group's copies would be counting one contribution ``tp`` times.

That is why this seam lives with the byte movements in ``ops/collectives/tp_bytes.py`` and not with
the fixed reduction tree, and why the wrapper preserves the registered ``embed.lookup`` impl id
rather than inventing one: the arithmetic is unchanged at every degree, and a TP=8 engine's
embedding output is bitwise the TP=1 trainer's. Only the movement differs, and the movement is
recorded as the input it is.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..core.bindings import BoundOp
from ..schema import Placement, ShardAxis, col, torch_dtype
from .component import Component, PlacementError

#: Family policy, not an argument: the embedding table is held bf16 on both sides.
HELD_DTYPE = "bf16"

#: What the vocab-parallel wrapper does, named on the resolution so a peer comparison can see it.
VOCAB_PARALLEL = "select_masked_then_tree_all_reduce"


class Embedding(Component):
    """The input embedding table, registered at GLOBAL (padded) vocabulary size on ``device``.

    Args:
        vocab: the PADDED vocabulary -- the table's row count, which is what the checkpoint holds
            and what the head's column count must match. Padding rows exist so the row count divides
            the TP degree; they are never selected by a real token id.
        hidden: the residual width, and the table's column count.
        device: ``"meta"`` by default. Construction allocates no bytes.
    """

    SLOT_OPS = MappingProxyType({"lookup": "embed.lookup"})
    SLOTS = tuple(SLOT_OPS)

    #: PER TOKEN: a lookup reads one id and the vocab-parallel fold reduces over the VOCAB shards of
    #: that one row, never across rows, so a context-parallel cut gives this rank a subset of the ids
    #: and every embedding it returns is the cp=1 embedding of that id. See ``nn/mlp.py``.
    CONTEXT_PARALLEL = "per token: a lookup of one id, folded over vocab shards and never across tokens"

    def __init__(self, *, vocab: int, hidden: int, device: torch.device | str = "meta") -> None:
        if min(vocab, hidden) < 1:
            raise ValueError(f"Embedding: vocab and hidden must be >= 1, got {(vocab, hidden)}")
        super().__init__()
        self.vocab, self.hidden = vocab, hidden
        self.weight = nn.Parameter(torch.empty(vocab, hidden, dtype=torch_dtype(HELD_DTYPE), device=device))

    # -- declarations -----------------------------------------------------------------------------

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """Split by vocabulary ROW. The rows are the output dim of the lookup, so it is a ``col``
        axis exactly as the head's is -- and holding both under one declaration is what makes a tied
        pair shardable at all."""
        return {"weight": col()}

    def facts(self) -> Mapping[str, Any]:
        return {"kind": "embed", "vocab": self.vocab, "hidden": self.hidden, "held_dtype": HELD_DTYPE}

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        tp = placement.tp.size
        if self.vocab % tp:
            raise PlacementError(
                f"{self.site}: the padded vocabulary {self.vocab} does not divide tp={tp}; the vocab-parallel "
                f"select maps a token id to its owner by integer division and needs equal shards"
            )
        base = self.bind_op("embed.lookup", site=f"{self.site}.lookup", inputs={"tp": tp})
        if tp == 1:
            self.slots.lookup = base
            return
        from ..ops.collectives.tp_bytes import make_vocab_parallel_embed

        # The registered impl id is PRESERVED: the gather-and-select computes the same bits the
        # single-rank lookup does, so an id of its own would digest as a different op against a peer
        # that only differs in degree. What changed is the movement, and it is recorded as an input.
        self.slots.lookup = BoundOp(
            base.op,
            base.impl,
            base.version,
            base.provider,
            {**base.inputs, "vocab_parallel": VOCAB_PARALLEL},
            make_vocab_parallel_embed(base.fn, placement),
            owns=base.owns,
        )

    # -- forward ----------------------------------------------------------------------------------

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.slots.lookup(input_ids, self.weight)

    def extra_repr(self) -> str:
        return f"vocab={self.vocab}, hidden={self.hidden}"


__all__ = ["HELD_DTYPE", "VOCAB_PARALLEL", "Embedding"]
