"""L0 (CPU) -- check 1: the config digest."""

from __future__ import annotations

import dataclasses

from isoexec.checks.config import config_digest
from isoexec.models.qwen3_5_35b_a3b import tiny_configs


def test_the_same_config_digests_the_same_twice():
    cfg = tiny_configs()["tiny_moe"]
    assert config_digest(cfg) == config_digest(dataclasses.replace(cfg))
    assert len(config_digest(cfg)) == 64


def test_two_configs_differing_in_one_field_digest_differently():
    cfgs = tiny_configs()
    cfg = cfgs["tiny_moe"]
    assert config_digest(cfg) != config_digest(dataclasses.replace(cfg, model_id=cfg.model_id + "x"))
    assert config_digest(cfg) != config_digest(cfgs["tiny_dense"])
