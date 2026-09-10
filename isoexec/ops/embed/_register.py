"""Registry entries for the ``embed`` family.

``embed.lookup`` is a pure row gather -- no floating-point arithmetic -- so there is nothing for a
host to decide and nothing to pin. Under TP the host's ``shard()`` replaces it with a vocab-parallel
gather plus ``collectives.tree_all_reduce`` of the masked partials, and it is that op's pins that
carry the reduction. ``embed.ngram_hash_ple`` is reserved (PLE deferred) and deliberately
unregistered.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OpSpec

_SM90 = frozenset({"sm90"})


def register(reg) -> None:
    reg.register_op(OpSpec(name="embed.lookup").add_impl(ImplSpec(impl_id="eager", version=1, supported_archs=_SM90)))
