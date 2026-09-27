"""Shared ordered comparisons of checkpoint renames, packing recipes and value transforms. Families
supply their model and incumbent dialect builders; ordering is part of checkpoint identity.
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
        """Check public key lookup for every rename and packed member on both sides."""
        got, want = self.pair(hf)
        keys = [key for _, key in want.renames]
        assert len(set(keys)) == len(keys), "the incumbent emits an HF key twice"
        for key in keys:
            assert self.key_to_logical(key, got) == self.incumbent.hf_key_to_logical(key, want), key
        return got, want


def assert_in_order(got, want, kind: str) -> None:
    """Compare ordered rows field for field, preserving digest-relevant sequence."""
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
