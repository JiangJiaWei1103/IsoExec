"""Pinned configuration digests in ``fixtures/config_digests.json``. Re-pin only with a ``# digest-bump:`` commit trailer listing each old -> new config digest."""

import json
import os

import pytest

from isoexec.models.qwen3_5_9b.config import HF_9B
from isoexec.models.qwen3_5_35b_a3b import (
    import_hf,
    tiny_configs,
)
from isoexec.models.qwen3_6_27b.config import HF_27B
from isoexec.schema import (
    GDN,
    Attn,
    ModelConfig,
    config_digest,
    config_from_json,
    config_json,
)

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
REAL_27B = (
    "/mnt/local_store/hf/hub/models--Qwen--Qwen3.6-27B/snapshots/"
    "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9/config.json"
)


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


def all_configs() -> dict[str, ModelConfig]:
    tiny = tiny_configs()
    return {
        "qwen3_5_35b_a3b": import_hf(load("qwen3_5_35b_a3b_config.json")),
        "qwen3_5_9b": import_hf(HF_9B),
        "qwen3_6_27b": import_hf(HF_27B),
        "tiny_moe": tiny["tiny_moe"],
        "tiny_dense": tiny["tiny_dense"],
    }


def test_pinned_config_digests():
    pinned = load("config_digests.json")
    got = {name: config_digest(cfg) for name, cfg in all_configs().items()}
    assert got == pinned, "config digest moved; see the module docstring (digest-bump trailer required)"


@pytest.mark.parametrize("name", ["qwen3_5_35b_a3b", "qwen3_5_9b", "qwen3_6_27b", "tiny_moe", "tiny_dense"])
def test_config_json_round_trips(name):
    cfg = all_configs()[name]
    back = config_from_json(config_json(cfg))
    assert back == cfg and config_digest(back) == config_digest(cfg)


def test_geometry_of_each_shipped_config():
    cfgs = all_configs()
    c35, c9, c27 = cfgs["qwen3_5_35b_a3b"], cfgs["qwen3_5_9b"], cfgs["qwen3_6_27b"]
    assert c35.mtp is not None and c9.mtp is not None and c27.mtp is not None
    assert (c35.hidden, len(c35.layers), c35.mtp.depth) == (2048, 41, 1)
    assert (c9.hidden, len(c9.layers), c9.mtp.depth) == (4096, 33, 1)
    assert (c27.hidden, len(c27.layers), c27.mtp.depth) == (5120, 65, 1)
    # Full attention retains sigmoid; GDN value-head geometry differs between the checkpoints.
    attn27 = next(m for m, _ in c27.layers if isinstance(m, Attn))
    attn9 = next(m for m, _ in c9.layers if isinstance(m, Attn))
    assert (attn27.out_gate, attn9.out_gate) == ("sigmoid", "sigmoid")
    gdn27 = next(m for m, _ in c27.layers if isinstance(m, GDN))
    gdn9 = next(m for m, _ in c9.layers if isinstance(m, GDN))
    assert (gdn27.num_value_heads, gdn9.num_value_heads) == (48, 32)
    # the MoE row of the 35B; the two dense models have none
    moe = c35.layers[0][1]
    assert (moe.num_experts, moe.top_k, moe.intermediate_size, moe.shared_intermediate) == (256, 8, 512, 512)
    assert all(mlp.num_experts == 0 for _, mlp in c9.layers + c27.layers)


def test_every_config_digest_is_distinct():
    digests = {name: config_digest(cfg) for name, cfg in all_configs().items()}
    assert len(set(digests.values())) == len(digests)
    assert all(len(d) == 64 and int(d, 16) >= 0 for d in digests.values())


@pytest.mark.skipif(not os.path.isfile(REAL_27B), reason="no Qwen3.6-27B checkpoint on this node")
def test_real_27b_config_json_imports_to_the_pinned_digest():
    """The released 27B ``config.json`` carries a root ``language_model_only`` the literal does not;
    the importer must ignore it rather than refuse, and the resulting config must be the same one."""
    with open(REAL_27B, encoding="utf-8") as f:
        raw = json.load(f)
    assert config_digest(import_hf(raw)) == load("config_digests.json")["qwen3_6_27b"]
