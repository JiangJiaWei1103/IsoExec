"""L0: census snapshot for the 35B table (regions per family, site counts) and the tiny variants."""

import json
import os

import pytest

from isoexec.models.qwen3_5_35b_a3b import (
    import_hf,
    tiny_configs,
)
from isoexec.schema import REGION_IDS, census, sites

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def cfg35():
    with open(os.path.join(FIX, "qwen3_5_35b_a3b_config.json"), encoding="utf-8") as f:
        return import_hf(json.load(f))


# 30 GDN + 10 attention decoder rows + 1 attention MTP row; 41 MoE rows; 41 seams each side; stack.
EXPECTED_35B = {
    "attention.core.gqa": 11,
    "attention.gate": 11,
    "conv.short": 30,
    "embed.lookup": 1,
    "gdn.core": 30,
    "gdn.gating": 30,
    "gdn.l2norm": 30,
    "logprobs.head": 1,
    "logprobs.lm_head_slice": 1,
    "logprobs.log_softmax": 1,
    "mm": 30 * 2 + 11 * 2,
    "moe.combine": 41,
    "moe.expert_mlp": 41,
    "moe.route_mechanics": 41,
    "moe.route_score": 41,
    "moe.shared_expert": 41,
    "norms.gated_out": 30,
    "norms.qk": 11,
    "norms.rms.final": 1,
    "norms.rms.pre_attn": 41,
    "norms.rms.pre_mlp": 41,
    "residual.add.attn": 41,
    "residual.add.mlp": 41,
    "rope.apply": 11,
}


def test_35b_census_snapshot(cfg35):
    regs = census(cfg35)
    got = {r.op_family: len(r.sites) for r in regs}
    assert got == EXPECTED_35B
    assert set(got) <= REGION_IDS
    # what the hybrid does NOT reach
    assert not {
        "mlp.act",
        "residual.hc_mix",
        "moe.hash_lookup",
        "indexer.score",
        "relpos.bias",
    } & set(got)
    by = {r.op_family: r.sites for r in regs}
    assert by["gdn.core"][0] == "lm.layers.0.mixer.core" and by["gdn.core"][-1] == "lm.layers.38.mixer.core"
    assert by["attention.core.gqa"][-1] == "mtp.0.layers.mixer.core"
    assert by["norms.rms.pre_attn"][-1] == "mtp.0.layers.seam_attn.pre_norm"
    assert by["logprobs.head"] == ("lm.head",)
    all_sites = [s for s, _ in sites(cfg35)]
    assert len(all_sites) == len(set(all_sites)) == sum(EXPECTED_35B.values())


def test_tiny_census():
    moe, dense = tiny_configs()["tiny_moe"], tiny_configs()["tiny_dense"]
    m = {r.op_family: len(r.sites) for r in census(moe)}
    d = {r.op_family: len(r.sites) for r in census(dense)}
    assert m["gdn.core"] == 3 and m["attention.core.gqa"] == 2 and m["moe.expert_mlp"] == 5 and m["mm"] == 3 * 2 + 2 * 2
    assert (
        d["gdn.core"] == 3 and d["attention.core.gqa"] == 2 and d["mlp.act"] == 5 and d["mm"] == 3 * 2 + 2 * 2 + 5 * 2
    )
    assert "moe.route_score" not in d and "mlp.act" not in m
