"""Hash the constructed model before placement changes its membership or tensor shapes. The
document includes component facts, logical tensors, ties, and synchronized buffers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from isoexec.schema.digest import config_digest
from isoexec.checks import Refusal


class UnhashableFact(Refusal):
    """A component's ``facts()`` holds a value that has no canonical JSON form."""


class PlacedBeforeSnapshot(Refusal):
    """A config snapshot was asked for from a tree that placement has already reached."""


def _plain(value: Any, *, where: str) -> Any:
    """Convert a fact to canonical JSON data; tuples become lists."""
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
    """Serialize a logical tensor and its explicit shard fields."""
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
    """Return component facts by module path, including unexecuted subtrees whose weights are still
    loaded and synchronized.
    """
    from isoexec.nn.component import Component

    out: dict[str, dict] = {}
    for path, module in model.named_modules():
        if isinstance(module, Component):
            site = path or "<root>"
            out[site] = {
                str(key): _plain(value, where=f"{site}.facts().{key}") for key, value in sorted(module.facts().items())
            }
    return out


def config_document(model: Any) -> dict:
    """Build the canonical configuration document, preserving parameter and buffer registration
    order.
    """
    from isoexec.nn.inspect import inventory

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
    """Hash the constructed component tree; admission uses config_snapshot to enforce pre-placement
    capture.
    """
    return _digest(config_document(model))


@dataclass(frozen=True)
class ConfigSnapshot:
    """Pre-placement configuration digest with component, tensor, and expected execution-site
    counts.
    """

    digest: str
    components: int
    tensors: int
    execution_sites: tuple[str, ...] = ()


def config_snapshot(model: Any) -> ConfigSnapshot:
    """Capture the full model before placement or pipeline slicing. Refuse already-placed
    components and retain expected execution sites for pipeline coverage validation.
    """
    from isoexec.nn.component import Component

    for path, module in model.named_modules():
        if isinstance(module, Component) and module.placed:
            raise PlacedBeforeSnapshot(
                f"digests.config: {path or '<root>'} has already been placed, so this tree may have been "
                f"pruned (a mixture drops the experts another EP rank owns at apply_placement) and its "
                f"document would state this rank's model rather than the model. Snapshot the meta tree "
                f"before nn.place() and hand the result to state_for(config=...)"
            )
    doc = config_document(model)
    from isoexec.nn.inspect import executed_modules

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
