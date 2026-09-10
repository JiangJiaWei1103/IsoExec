"""L0: CHECK 1's digest for every shipped config, pinned in ``fixtures/digests.json``.

``config_digest(cfg)`` is ``sha256(json.dumps(asdict(cfg), sort_keys=True))`` -- one projection over
the WHOLE config, so a numerics-bearing field cannot be silently outside it. A change here is a
handshake event: a trainer and an engine on different values refuse each other by name
(``digests.config``), so re-pin only with an explicit ``# digest-bump:`` commit trailer carrying the
old -> new pair per entry.

M6.3 SHRANK THIS FILE, AND WHAT IT DROPPED. The fixture used to pin an identity TRIPLE per entry:
``semantic`` (which was exactly this digest), ``numerical_policy`` (this digest plus the precision
variant) and ``deployment`` (a sha of the string ``"hf"``, identical on every row of every model
forever). Only the first survives, and the values are unchanged.

* ``numerical_policy`` folded precision into a CONFIG identity, which put the same model at two
  precision variants behind two model digests. Precision is a variant chosen BESIDE the config;
  where it belongs is check 2, whose digest carries the precision dict beside the resolved op table
  -- and there it is compared against the other side's RESOLVED table rather than against a
  derivation both sides make from the same file. ``checks/tests/test_execution_digest_cpu.py``
  asserts the rotation.
* ``deployment`` named the checkpoint dialect. There is one importer and one dialect; a constant
  compared against itself is not a check.
"""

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
