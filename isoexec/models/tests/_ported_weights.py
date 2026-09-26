"""PROOF 3 (L0, CPU): a ported folder's checkpoint mapping is the incumbent's, key for key -- the
driver, shared by the five folders.

The FULL mapping is compared, not a sample: every rename pair in order, every packing recipe in
order, and every value transform, for the tiny synthetic checkpoint and for the real one. The order
matters for the same reason the inventory's does: it is what the deployment digest covers.

The mapping is derived from the constructed MODEL on one side and from a ``ModelConfig`` on the
other, so equality says the module tree and the layer table name the same checkpoint -- which is
the half of a port that a forward comparison cannot see. A wrong HF name does not produce wrong
numbers; it produces correct numbers computed from the wrong bytes, or a silent coverage hole.

A folder supplies a :class:`Dialect` as ``DIALECT`` and an ``hf`` fixture parametrized over its two
checkpoints (the fixture's param ids are what name the cases), then imports the cases it owes and
writes its own sharp edges.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any


@dataclasses.dataclass(frozen=True)
class Dialect:
    """The doors one folder's mapping is read through, bound once so the cases can be shared."""

    fixtures: Any
    """The folder's ``_fixtures`` module."""
    model: type
    """The folder's ``Model``."""
    dialect_map: Callable
    """The folder's ``hf_dialect_map``."""
    key_to_logical: Callable
    """The folder's ``hf_key_to_logical``."""
    value_transforms: Callable
    """The folder's ``hf_value_transforms``."""
    covers: Callable
    """The folder's ``check_dialect_covers``."""
    incumbent: Any
    """The incumbent folder's ``weights`` module -- the oracle for all three lists."""

    def pair(self, hf: dict):
        """``(this folder's dialect map, the incumbent's)`` from one HF dict."""
        cfg, incumbent_cfg = self.fixtures.configs(hf)
        return self.dialect_map(self.model(cfg)), self.incumbent.hf_dialect_map(incumbent_cfg)

    def transforms(self, hf: dict):
        """``(this folder's value transforms, the incumbent's)`` from one HF dict."""
        cfg, incumbent_cfg = self.fixtures.configs(hf)
        return self.value_transforms(self.model(cfg)), self.incumbent.hf_value_transforms(incumbent_cfg)

    def every_key_resolves(self, hf: dict):
        """Every HF key the incumbent emits resolves to the same logical tensors on both sides.

        Returns the two maps, so a folder can go on to name the keys that are ITS dialect's --
        the ones it drops, and the ones from a sibling family it must refuse.
        """
        got, want = self.pair(hf)
        keys = [key for _, key in want.renames]
        assert len(set(keys)) == len(keys), "the incumbent emits an HF key twice"
        for key in keys:
            assert self.key_to_logical(key, got) == self.incumbent.hf_key_to_logical(key, want), key
        return got, want


def assert_in_order(got, want, kind: str) -> None:
    """Two sequences are equal ELEMENT BY ELEMENT, reporting the first index that differs.

    The length is checked first and the whole-sequence equality last, so a map that is right up to
    a missing row reads as "rename 412 differs" rather than as two multi-thousand-entry reprs.
    """
    assert len(got) == len(want), f"{len(got)} {kind}s vs {len(want)}"
    for i, (a, b) in enumerate(zip(got, want)):
        assert a == b, f"{kind} {i}:\n got: {a}\nwant: {b}"
    assert got == want


def test_every_rename_pair_matches_the_incumbent_in_order(request, hf):
    got, want = request.module.DIALECT.pair(hf)
    assert got.name == want.name
    assert_in_order(got.renames, want.renames, "rename")


def test_the_mapping_covers_every_tensor_of_the_model_exactly_once(request, hf):
    """Every tensor the model holds has exactly one source in the map, and nothing is orphaned."""
    dialect = request.module.DIALECT
    cfg, _ = dialect.fixtures.configs(hf)
    model = dialect.model(cfg)
    dialect.covers(model, dialect.dialect_map(model))
