"""Which lookup serves ``embed.lookup`` on the live arch.

A pure row gather -- no floating-point arithmetic -- so there is nothing for a host to decide,
nothing to pin and nothing to select. Megatron's ``VocabParallelEmbedding`` at TP=1 is
``F.embedding``, and under TP the caller wraps THIS callable in the vocab-parallel gather while
keeping the registered impl id: the gather-and-select computes the same bits the single-rank lookup
does, so an id of its own would digest as a different op against a peer that only differs in degree.

``embed.ngram_hash_ple`` is reserved (PLE deferred) and deliberately unregistered, so asking for it
refuses rather than resolving to the row gather.
"""

from __future__ import annotations

from typing import Any

from .._resolve import refuse, resolution

#: The impl id ``spec.py`` declares for the row gather.
LOOKUP_IMPL = "eager"


def resolve(op: str, *, site: str, **unused: Any):
    """The vocabulary row gather on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="the lookup takes no caller-supplied fact; the TP degree is recorded, not selected on.")
    if op != "embed.lookup":
        raise refuse(op, site=site, asked={}, on_offer=("embed.lookup",),
                     why="embed.ngram_hash_ple is reserved and deliberately unregistered.")
    from .eager import embed_lookup

    return resolution(op, LOOKUP_IMPL, embed_lookup, provider="ops.embed", site=site)


__all__ = ["LOOKUP_IMPL", "resolve"]
