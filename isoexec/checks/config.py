"""Check 1 -- the config digest: what model each peer BUILT, hashed.

Two processes that resolved different model configurations are not running the same model, whatever
their kernels agree about. This module states that digest for both of the sources a host can have.

A folder that composes ``isoexec.nn`` has no ``ModelConfig`` at the handshake; it
has the model. :func:`config_document` hashes what the CONSTRUCTED tree declares:

* ``facts`` -- ``{site: component.facts()}`` for every :class:`~isoexec.nn.component.Component`:
  its kind and every constructor value that changes the numbers it computes.
* ``inventory`` -- one ordered row per logical tensor: FQN, full logical shape, held dtype and the
  ``ShardAxis`` fields. Read off the meta-built parameters, so the row IS the registration.
* ``ties`` -- the parameter-identity ties (one ``nn.Parameter`` under two names).
* ``buffers`` -- the same row shape, for the buffers that travel with the weights.

This is strictly more than the old config hash saw. A config hash compares the INPUT to
construction; these rows compare what construction PRODUCED, so a head count, an epsilon, a held
dtype, a tie or a shard rule the constructor got wrong is a difference the two peers can see even
when they were handed the same ``config.json``.

PLACEMENT INDEPENDENCE. The document must be the same on every rank, because the two peers of a
handshake legitimately run different placements: a trainer at TP=4 and an engine at TP=8 are the
qualified pair. Both ingredients are placement-independent BY CONSTRUCTION -- ``facts()`` reports
the constructor's global values and a meta-built parameter is registered at GLOBAL shape -- and
that is checked at TP x PP in ``tests/test_config_tree_cpu.py``. What is NOT placement-independent
is the tree's MEMBERSHIP, and there are exactly two ways it shrinks: expert pruning
(``MoE.apply_placement`` unregisters the experts another EP rank owns) and pipeline slicing. Both
happen at or after placement, so the document is captured BEFORE it: :func:`config_snapshot`
refuses a tree any component has already been placed on, by site, which makes "before" a check
rather than a comment.

THE CLAUSE THIS MODULE DELIBERATELY DOES NOT IMPLEMENT. ``docs/contract-redesign.md`` section 3
ends with "Even identical detectable construction mistakes on both peers must fail local validation
against intent." A later reader should not try to move that here: it is unsatisfiable by a
comparison between two peers, because identical mistakes agree BY DEFINITION. Where it does live:
SHAPE, DTYPE and TIE mistakes are refused LOCALLY by strict load, because the checkpoint is the
intent; NON-SHAPE facts -- an epsilon, a norm convention, a routing mode, a rope theta -- have no
checkpoint witness at all, and their only statement of intent is the ``config.json`` the importer
already read, so a runtime check against it would be a SECOND COPY of ``Model.__init__``. A second
copy drifts; it does not verify. The honest place for "the importer built what the checkpoint asked
for" is the one-way importer's own tests in each model folder.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..schema.digest import config_digest
from . import Refusal


class UnhashableFact(Refusal):
    """A component's ``facts()`` holds a value that has no canonical JSON form."""


class PlacedBeforeSnapshot(Refusal):
    """A config snapshot was asked for from a tree that placement has already reached."""


def _plain(value: Any, *, where: str) -> Any:
    """A fact's canonical JSON form; tuples become lists, everything else must be plain data.

    The same rule ``checks/execution.py`` applies to a resolved op's inputs, restated rather than
    imported so that neither module's canonical form can be changed on behalf of the other: these
    two are the peer-compared documents, and they are allowed to disagree about nothing.
    """
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v, where=where) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _plain(v, where=where) for k, v in sorted(value.items())}
    raise UnhashableFact(
        f"digests.config: {where} holds {value!r} of type {type(value).__name__}, which has no canonical "
        f"JSON form; a fact is a value the two peers compare, so it must be plain data"
    )


def _row(tensor: Any) -> list:
    """One logical tensor as the document states it: name, shape, held dtype, then the shard fields.

    The ``ShardAxis`` is spelled out FIELD BY FIELD rather than as its ``repr``. A repr is a Python
    formatting decision -- a defaulted field that stops being printed would rotate every config
    digest in the fleet without a single number changing -- and the fields are the declaration.
    """
    axis = tensor.shard
    return [
        tensor.name,
        list(tensor.shape),
        tensor.dtype,
        axis.kind,
        axis.dim,
        axis.stride,
        axis.units,
        None if axis.segments is None else [list(segment) for segment in axis.segments],
        axis.reduce,
    ]


def component_facts(model: Any) -> dict[str, dict]:
    """``{site: facts()}`` for every component of ``model``, keyed by its ``named_modules()`` path.

    The walk is ``named_modules()`` and NOT ``nn.inspect.executed_modules``, which is the one place
    this document deliberately covers more of the tree than the execution records do. An unexecuted
    subtree -- Qwen3.5's MTP row -- runs on neither host, so it contributes no resolved op and no
    site to the execution digest; its parameters are nonetheless loaded, sharded and synced, and a
    peer that built that row from a different hidden size or a different norm convention is holding
    different weights under the same logical names. Those rows are part of model identity, so they
    are part of this hash. ``inventory`` already ignores the unexecuted declaration for exactly the
    same reason, and the two halves of the document therefore cover the same tree.
    """
    from ..nn.component import Component

    out: dict[str, dict] = {}
    for path, module in model.named_modules():
        if isinstance(module, Component):
            site = path or "<root>"
            out[site] = {
                str(key): _plain(value, where=f"{site}.facts().{key}") for key, value in sorted(module.facts().items())
            }
    return out


def config_document(model: Any) -> dict:
    """The canonical document this model's config digest is the sha256 of.

    ``{"facts": ..., "inventory": [...], "ties": [...], "buffers": [...]}``. ``inventory`` and
    ``buffers`` keep ``named_parameters()`` ORDER rather than being sorted: the order is the
    checkpoint vocabulary's order, it is what the weight sync walks, and a document that sorted it
    away would stop noticing a model whose rows were registered in a different sequence.
    """
    from ..nn.inspect import inventory

    inv = inventory(model)
    return {
        "facts": component_facts(model),
        "inventory": [_row(tensor) for tensor in inv.tensors.values()],
        "ties": [[tie.logical, list(tie.aliases), tie.owner] for tie in inv.ties],
        "buffers": [_row(tensor) for tensor in inv.buffers.values()],
    }


def _digest(doc: Mapping[str, Any]) -> str:
    """The one canonical hash of a config document: sorted keys, no separator padding."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def tree_config_digest(model: Any) -> str:
    """``sha256`` of :func:`config_document` -- the config digest of a composed component tree.

    Public so that a test, a preflight or a report can hash a tree at any moment. The HANDSHAKE
    takes its value from :func:`config_snapshot`, which is this same hash with the "before
    placement" guard in front of it -- one hashing expression, so the two can never part.
    """
    return _digest(config_document(model))


@dataclass(frozen=True)
class ConfigSnapshot:
    """The config digest of a component tree, taken before placement could shrink it.

    A type rather than a bare hex string so that
    :func:`~isoexec.checks.handshake.state_for` can tell a snapshot from any other 64 characters: a
    host that passed the wrong string would otherwise stamp a well-formed digest that means nothing.
    ``components`` and ``tensors`` ride along unhashed, for the receipt -- "32189 tensors over 208
    components", for the shipped Qwen3.5-35B-A3B, is the sentence that makes a pipeline peer's or a
    pruned rank's smaller number obvious at a glance.
    """

    digest: str
    components: int
    tensors: int
    execution_sites: tuple[str, ...] = ()


def config_snapshot(model: Any) -> ConfigSnapshot:
    """Capture ``model``'s config digest, refusing a tree placement has already reached.

    The guard is the whole point. ``MoE.apply_placement`` unregisters the experts another EP rank
    owns, so a snapshot taken afterwards states this RANK's model rather than the model, and two
    peers at different EP degrees would then disagree about a config neither of them got wrong. The
    refusal is by site, because ``Component.placed`` is exactly the witness -- placement is the one
    moment that prunes, and a component that has been placed is a component that has been past it.

    The snapshot retains expected execution sites so install-time PP aggregation can
    verify that all stages together cover this model.

    Pipeline slicing before this call has no such witness: a host that builds only its own stage's rows has a tree
    that was never whole, and nothing in it records what was left out. That one is a HOST
    obligation, stated here and checked by the handshake only in the sense that two stages that
    snapshotted different subsets will disagree at ``digests.config`` and say so.
    """
    from ..nn.component import Component

    for path, module in model.named_modules():
        if isinstance(module, Component) and module.placed:
            raise PlacedBeforeSnapshot(
                f"digests.config: {path or '<root>'} has already been placed, so this tree may have been "
                f"pruned (a mixture drops the experts another EP rank owns at apply_placement) and its "
                f"document would state this rank's model rather than the model. Snapshot the meta tree "
                f"before nn.place() and hand the result to state_for(config=...)"
            )
    doc = config_document(model)
    from ..nn.inspect import executed_modules

    sites = tuple(sorted(path or "<root>" for path, module in executed_modules(model) if isinstance(module, Component)))
    return ConfigSnapshot(
        digest=_digest(doc), components=len(doc["facts"]), tensors=len(doc["inventory"]), execution_sites=sites
    )


__all__ = [
    "ConfigSnapshot",
    "PlacedBeforeSnapshot",
    "UnhashableFact",
    "component_facts",
    "config_digest",
    "config_document",
    "config_snapshot",
    "tree_config_digest",
]
