"""L0: the logical sub-tensor table and the HF dialect map cover the REAL checkpoint key sets
(35B-A3B and 9B safetensors indexes) exactly; shard axes; recipes; unknown-key refusal."""

import json
import os

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.qwen3_5_35b_a3b import (
    hf_dialect_map,
    hf_key_to_logical,
    import_hf,
    sub_tensor_table,
    tiny_configs,
)
from isoexec.models.qwen3_5_35b_a3b.weights import (
    CONV_W_SEGMENTS,
    IGNORED_HF_PREFIXES,
    PACKING_NOTES,
    check_dialect_covers,
)
from isoexec.schema import col, expert, replicated, row

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def cfg35():
    return import_hf(load("qwen3_5_35b_a3b_config.json"))


@pytest.fixture(scope="module")
def cfg9():
    return import_hf(load("qwen3_5_9b_config.json"))


@pytest.mark.parametrize(
    "cfg_name,keys_name",
    [("cfg35", "qwen3_5_35b_a3b_lm_keys.json"), ("cfg9", "qwen3_5_9b_lm_keys.json")],
)
def test_dialect_covers_real_checkpoint_keys_exactly(cfg_name, keys_name, request):
    cfg = request.getfixturevalue(cfg_name)
    dmap = hf_dialect_map(cfg)
    assert dmap == hf_dialect_map(cfg)
    real = set(load(keys_name))
    ours = {hf for _, hf in dmap.renames}
    assert ours == real, f"missing from dialect: {sorted(real - ours)[:5]}; extra: {sorted(ours - real)[:5]}"
    check_dialect_covers(cfg, dmap)
    # every real key resolves to logical tensors that exist
    table = sub_tensor_table(cfg)
    reached = set()
    for k in sorted(real):
        targets = hf_key_to_logical(k, dmap)
        assert targets is not None
        for t in targets:
            assert t in table
            assert t not in reached
            reached.add(t)
    assert reached == set(table)


def test_ignored_and_unknown_keys(cfg35):
    dmap = hf_dialect_map(cfg35)
    assert IGNORED_HF_PREFIXES == ("model.visual.",)
    assert hf_key_to_logical("model.visual.blocks.0.attn.qkv.weight", dmap) is None
    with pytest.raises(DialectError, match="in_proj_qkvz"):
        hf_key_to_logical("model.language_model.layers.0.linear_attn.in_proj_qkvz.weight", dmap)
    with pytest.raises(DialectError, match="unknown HF weight key"):
        hf_key_to_logical("model.language_model.layers.3.self_attn.gate_proj.weight", dmap)
    with pytest.raises(DialectError):
        hf_key_to_logical("model.language_model.layers.40.input_layernorm.weight", dmap)  # no layer 40 in the decoder


def test_recipes_and_packing(cfg35):
    dmap = hf_dialect_map(cfg35)
    recipes = {r.physical: r for r in dmap.recipes}
    q = recipes["lm.layers.3.mixer.q_gate_packed"]
    assert q.members == ("lm.layers.3.mixer.q", "lm.layers.3.mixer.gate") and q.interleave == "gqa_grouped"
    qkv = recipes["lm.layers.0.mixer.qkv_packed"]
    assert (
        qkv.members == ("lm.layers.0.mixer.q", "lm.layers.0.mixer.k", "lm.layers.0.mixer.v")
        and qkv.interleave == "concat"
    )
    gu = recipes["lm.layers.0.mlp.experts.gate_up_packed"]
    assert len(gu.members) == 512 and gu.members[:2] == (
        "lm.layers.0.mlp.experts.0.gate",
        "lm.layers.0.mlp.experts.0.up",
    )
    assert len(recipes["lm.layers.0.mlp.experts.down_packed"].members) == 256
    # decoder experts are fused, MTP experts are per-expert renames
    assert "mtp.0.layers.mlp.experts.gate_up_packed" not in recipes
    assert hf_key_to_logical("mtp.layers.0.mlp.experts.7.up_proj.weight", dmap) == ("mtp.0.layers.mlp.experts.7.up",)
    assert hf_key_to_logical("model.language_model.layers.3.self_attn.q_proj.weight", dmap) == q.members
    assert hf_key_to_logical("mtp.fc.weight", dmap) == ("mtp.0.proj.weight",)
    assert hf_key_to_logical("mtp.pre_fc_norm_embedding.weight", dmap) == ("mtp.0.enorm.weight",)
    assert set(PACKING_NOTES) == {
        "q_gate_packed",
        "qkv_packed",
        "gate_up_packed",
        "down_packed",
    }
    assert CONV_W_SEGMENTS == ("q", "k", "v")
    # recipe count: 11 attention q|gate, 30 qkv, 40 x 2 expert stacks
    assert len(dmap.recipes) == 11 + 30 + 80


def test_shapes_dtypes_and_shard_axes(cfg35):
    t = sub_tensor_table(cfg35)
    H = 2048
    assert t["lm.embed.weight"].shape == (248320, H) and t["lm.embed.weight"].shard == col()
    assert t["lm.head.weight"].shape == (248320, H) and t["lm.head.weight"].dtype == "bf16"
    assert t["lm.final_norm.weight"].shard == replicated()
    a = "lm.layers.3.mixer."
    assert t[a + "q"].shape == (16 * 256, H) and t[a + "q"].shard == col()
    assert t[a + "gate"].shape == (16 * 256, H)
    assert t[a + "k"].shape == (2 * 256, H) and t[a + "k"].shard == col(units=2)
    assert t[a + "v"].shard == col(units=2)
    assert t[a + "o"].shape == (H, 16 * 256) and t[a + "o"].shard == row()
    # the per-head qk norms are replicated but their grads are per-rank partial: SUM over the TP group
    assert t[a + "q_norm"].shape == (256,) and t[a + "q_norm"].shard == replicated(reduce="sum_over_tp")
    assert t[a + "k_norm"].shard.reduce == "sum_over_tp"
    g = "lm.layers.0.mixer."
    assert t[g + "q"].shape == (2048, H) and t[g + "q"].shard == col(units=16)
    assert t[g + "v"].shape == (4096, H) and t[g + "z"].shard == col(units=32)
    assert t[g + "beta"].shape == (32, H) and t[g + "alpha"].shard == col(units=32)
    # conv_w's channel axis is q | k | v and the three segments do NOT share a unit count
    assert t[g + "conv_w"].shape == (8192, 1, 4)
    assert t[g + "conv_w"].shard == col(segments=((2048, 16), (2048, 16), (4096, 32)))
    assert (t[g + "A_log"].shape, t[g + "A_log"].dtype) == ((32,), "bf16")  # held bf16 (sharp edge 3)
    assert (t[g + "dt_bias"].shape, t[g + "dt_bias"].dtype) == ((32,), "bf16")
    assert (
        t[g + "out_norm"].shape,
        t[g + "out_norm"].dtype,
        t[g + "out_norm"].shard,
    ) == (
        (128,),
        "bf16",
        replicated(reduce="sum_over_tp"),
    )  # zero-centered bf16 (sharp edge 2), grads summed over TP
    assert t[g + "o"].shape == (H, 4096)
    m = "lm.layers.0.mlp."
    assert (
        t[m + "router.weight"].shape,
        t[m + "router.weight"].dtype,
        t[m + "router.weight"].shard,
    ) == ((256, H), "fp32", replicated())
    assert t[m + "experts.255.gate"].shape == (512, H) and t[m + "experts.255.gate"].shard == expert()
    assert t[m + "experts.0.down"].shape == (H, 512)
    assert t[m + "shared.gate"].shard == col() and t[m + "shared.down"].shard == row()
    assert t[m + "shared.expert_gate"].shape == (1, H)
    assert t["mtp.0.proj.weight"].shape == (H, 2 * H) and t["mtp.0.enorm.weight"].shape == (H,)
    assert "mtp.0.layers.mixer.q" in t and "mtp.0.layers.mlp.experts.0.down" in t
    # totals: embed + head + final + 41x(2 norms) + 30x11 gdn + 11x7 attn + 41x(1 + 768 + 4) moe + mtp glue 4
    assert len(t) == 3 + 82 + 330 + 77 + 41 * 773 + 4


def test_dense_table(cfg9):
    t = sub_tensor_table(cfg9)
    assert t["lm.layers.0.mlp.gate"].shape == (12288, 4096) and t["lm.layers.0.mlp.down"].shard == row()
    assert t["lm.layers.3.mixer.k"].shard == col(units=4)
    assert "lm.layers.0.mlp.router.weight" not in t


def test_tiny_tables_consistent():
    for cfg in tiny_configs().values():
        check_dialect_covers(cfg, hf_dialect_map(cfg))
