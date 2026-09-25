"""The vocabulary lookup the trainer runs: ``embed.lookup:eager``.

Megatron's ``VocabParallelEmbedding`` at TP=1 is ``F.embedding`` and nothing else; under TP the
host's ``shard()`` (or ``nn/embed.py``) wraps this same callable in the vocab-parallel gather.
Moved here verbatim from ``runtimes/eager/host.py``; see ``ops/norms/eager.py`` for why.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def embed_lookup(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """mcore ``VocabParallelEmbedding`` at TP=1 == ``F.embedding``."""
    return F.embedding(ids, w)


__all__ = ["embed_lookup"]
