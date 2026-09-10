"""L0: the v4 config digest of every shipped config is pinned in ``fixtures/config_digests.json``.

``config_digest`` is ``sha256(json.dumps(asdict(cfg), sort_keys=True))`` over the ``schema/model.py``
dataclasses, so a pin here is a pin on the model's whole definition: geometry, rope, norms, routing,
the layer table and the MTP head. Re-pin only with an explicit ``# digest-bump:`` commit trailer
carrying the old -> new pair per config.

These digests were pinned in M3.1 through a bridge that projected the shipped v3 config onto the v4
dataclasses, before ``import_hf`` itself built one. The bridge is gone; the fixture is not, and the
rewritten importer reproduces every value it recorded -- which is what says the config swap moved no
model definition.
"""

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
    assert (c35.hidden, len(c35.layers), c35.mtp.depth) == (2048, 41, 1)
    assert (c9.hidden, len(c9.layers), c9.mtp.depth) == (4096, 33, 1)
    assert (c27.hidden, len(c27.layers), c27.mtp.depth) == (5120, 65, 1)
    # the 27B's two numerics deltas vs the 9B: a swish output gate and 48 GDN value heads
    attn27 = next(m for m, _ in c27.layers if isinstance(m, Attn))
    attn9 = next(m for m, _ in c9.layers if isinstance(m, Attn))
    assert (attn27.out_gate, attn9.out_gate) == ("swish", "sigmoid")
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
