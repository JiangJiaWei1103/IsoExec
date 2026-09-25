"""Check 1 -- the config digest: what model each peer BUILT, hashed.

Two processes that resolved different model configurations are not running the same model, whatever
their kernels agree about. This module states that digest for both of the sources a host can have.

THE TABLE SOURCE (unchanged). ``config_digest(cfg)`` is ``schema/digest.py``'s sha256 over canonical
``ModelConfig`` JSON. The five folders that still run ``common/Stack`` + ``OpTable`` hash the config
object they were handed, byte for byte as they always have, and nothing here moves for them.

THE TREE SOURCE (new). A folder that composes ``isoexec.nn`` has no ``ModelConfig`` at the
handshake; it has the model. :func:`config_document` hashes what the CONSTRUCTED tree declares:

* ``facts`` -- ``{site: component.facts()}`` for every :class:`~isoexec.nn.component.Component` in
  the tree. ``facts()`` is the one declaration a component makes about its own effective
  configuration -- its kind and every constructor value that changes the numbers it computes.
* ``inventory`` -- one ordered row per logical tensor: FQN, full logical shape, held dtype and the
  ``ShardAxis`` fields. Read off the meta-built parameters, so the row IS the registration.
* ``ties`` -- the parameter-identity ties (one ``nn.Parameter`` under two names).
* ``buffers`` -- the same row shape, for the buffers that travel with the weights.

This is strictly more than the old config hash saw. A config hash compares the INPUT to
construction; these rows compare what construction PRODUCED, so a head count, an epsilon, a held
dtype, a tie or a shard rule that the constructor got wrong is a difference the two peers can see
even when they were handed the same ``config.json``.

Placement independence
======================

The document must be the same on every rank of a deployment, because the two peers of a handshake
legitimately run different placements: a trainer at TP=4 and an engine at TP=8 are the qualified
pair, and a pipeline trainer's stage 0 and stage 1 are the same model. The two ingredients are
placement-independent BY CONSTRUCTION -- ``facts()`` reports the constructor's global values and a
meta-built parameter is registered at GLOBAL shape, because storage localization belongs to the
sharder and not to the module -- and this is checked, at TP x PP, in
``tests/test_config_tree_cpu.py``.

What is NOT placement-independent is the tree's MEMBERSHIP, and there are exactly two ways it
shrinks:

* EXPERT PRUNING. ``MoE.apply_placement`` unregisters the experts another EP rank owns, so a placed
  tree at EP=2 holds half the expert rows. The document then has half the inventory.
* PIPELINE SLICING. A stage holds only its own rows, so a sliced tree has fewer sites.

Both happen at or after placement, so the document is captured BEFORE it:
:func:`config_snapshot` refuses a tree any component has already been placed on, by site, which
makes "before" a check rather than a comment. A host takes the snapshot on the meta model it just
constructed and hands it to :func:`~isoexec.checks.handshake.state_for` beside the placed model.

The clause this module deliberately does not implement
======================================================

``docs/contract-redesign.md`` section 3 ends with "Even identical detectable construction mistakes
on both peers must fail local validation against intent." The peer digest is not where that lives,
and a later reader should not try to move it here, because the sentence is unsatisfiable by a
comparison between two peers: identical mistakes agree BY DEFINITION. Two processes that both built
``eps=1e-5`` where the checkpoint meant ``1e-6`` produce one document and one hex, and no amount of
strengthening this hash changes that -- a comparison can only ever refuse a DIFFERENCE.

Where it does live, in both halves:

* SHAPE, DTYPE and TIE mistakes are refused LOCALLY, by strict load, because the checkpoint is the
  intent. ``load(..., strict=True)`` refuses an unknown name, a duplicate, a wrong dtype and a wrong
  shape even at ``strict=False`` (see ``checks/weights.py`` and the README's ``load`` row), so a
  model built with the wrong head count cannot be filled from the checkpoint it claims to be. That
  refusal fires on one peer, against the bytes, and needs no second peer to disagree with it.
* NON-SHAPE facts -- an epsilon, a norm convention, a routing mode, a rope theta -- have no
  checkpoint witness at all: no tensor changes when ``eps`` does. Their only statement of intent is
  the ``config.json`` the importer read, and that document is already the input the constructor was
  driven by. A runtime check of the built value against it would therefore be a SECOND COPY of
  ``Model.__init__`` -- the same arithmetic written twice, in two files, by the same author, on the
  same day -- which is not an independent witness and is exactly the duplicate derivation the
  redesign exists to remove. A second copy drifts; it does not verify.

So this module hashes what was built and compares it with the peer. It does not pretend to audit
intent, and the honest place for "the importer built what the checkpoint asked for" is the one-way
importer's own tests in each model folder, where the HF dict and the constructed model are both in
hand.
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
                str(key): _plain(value, where=f"{site}.facts().{key}")
                for key, value in sorted(module.facts().items())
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


def config_snapshot(model: Any) -> ConfigSnapshot:
    """Capture ``model``'s config digest, refusing a tree placement has already reached.

    The guard is the whole point. ``MoE.apply_placement`` unregisters the experts another EP rank
    owns, so a snapshot taken afterwards states this RANK's model rather than the model, and two
    peers at different EP degrees would then disagree about a config neither of them got wrong. The
    refusal is by site, because ``Component.placed`` is exactly the witness -- placement is the one
    moment that prunes, and a component that has been placed is a component that has been past it.

    Pipeline slicing has no such witness: a host that builds only its own stage's rows has a tree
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
    return ConfigSnapshot(digest=_digest(doc), components=len(doc["facts"]), tensors=len(doc["inventory"]))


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
