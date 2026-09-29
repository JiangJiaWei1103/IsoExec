"""Pinned configuration digests in ``fixtures/digests.json``; precision belongs to execution identity. Re-pin only with a ``# digest-bump:`` commit trailer listing each old -> new entry."""

import dataclasses
import json
import os

import pytest

from isoexec.checks.config import config_digest
from isoexec.models.qwen3_5_35b_a3b import (
    import_hf,
    tiny_configs,
)

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


def all_configs() -> dict:
    """Every shipped config, by the name its digest is pinned under."""
    tiny = tiny_configs()
    return {
        "qwen3_5_35b_a3b": import_hf(load("qwen3_5_35b_a3b_config.json")),
        "qwen3_5_9b": import_hf(load("qwen3_5_9b_config.json")),
        "tiny_moe": tiny["tiny_moe"],
        "tiny_dense": tiny["tiny_dense"],
    }


def test_pinned_config_digests():
    pinned = load("digests.json")
    got = {name: config_digest(cfg) for name, cfg in all_configs().items()}
    assert got == pinned, "check 1's digest moved; see module docstring (digest-bump trailer required)"


def test_every_shipped_model_has_its_own_digest():
    digests = {name: config_digest(cfg) for name, cfg in all_configs().items()}
    assert len(set(digests.values())) == len(digests)
    assert all(len(v) == 64 and int(v, 16) >= 0 for v in digests.values())


@pytest.mark.parametrize("field,value", [("rms_eps", 1e-5), ("norm", "rms"), ("padded_vocab", 248448)])
def test_one_config_field_rotates_the_digest(field, value):
    """The negative for check 1: two configs differing in one field are two models."""
    cfg = all_configs()["qwen3_5_35b_a3b"]
    assert config_digest(dataclasses.replace(cfg, **{field: value})) != config_digest(cfg)
