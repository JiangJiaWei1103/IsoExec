"""PROOF 3 (L0, CPU): this folder's checkpoint mapping is the incumbent's, key for key.

The FULL mapping is compared, not a sample: every rename pair in order, every packing recipe in
order, and every value transform -- for the tiny synthetic checkpoint and for the real
Qwen3.5-35B-A3B (1478 renames, 121 recipes, 30 transforms). The order matters for the same reason
the inventory's does: it is what the deployment digest covers.

The mapping is derived from the constructed MODEL here and from a ``ModelConfig`` there, so equality
says the module tree and the layer table name the same checkpoint -- which is the half of the port
that a forward comparison cannot see. A wrong HF name does not produce wrong numbers; it produces
correct numbers computed from the wrong bytes, or a silent coverage hole.
"""

from __future__ import annotations

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_experimental import (
    Model,
    check_dialect_covers,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)
from isoexec.models.qwen3_5_35b_experimental.weights import (
    CONV_W_SEGMENTS,
    ONES_TO_ZERO_CENTERED,
    VALUE_TRANSFORMS,
)

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_moe"), pytest.param(F.real_hf, id="qwen3_5_35b_a3b")]


def _both(hf: dict):
    cfg, incumbent_cfg = F.configs(hf)
    return hf_dialect_map(Model(cfg)), incumbent_weights.hf_dialect_map(incumbent_cfg)


@pytest.mark.parametrize("hf", CASES)
def test_every_rename_pair_matches_the_incumbent_in_order(hf):
    got, want = _both(hf())
    assert got.name == want.name
    assert len(got.renames) == len(want.renames), f"{len(got.renames)} renames vs {len(want.renames)}"
    for i, (a, b) in enumerate(zip(got.renames, want.renames)):
        assert a == b, f"rename {i}:\n got: {a}\nwant: {b}"
    assert got.renames == want.renames


@pytest.mark.parametrize("hf", CASES)
def test_every_packing_recipe_matches_the_incumbent_in_order(hf):
    got, want = _both(hf())
    assert len(got.recipes) == len(want.recipes)
    for i, (a, b) in enumerate(zip(got.recipes, want.recipes)):
        assert a == b, f"recipe {i}:\n got: {a}\nwant: {b}"
    assert got.recipes == want.recipes


@pytest.mark.parametrize("hf", CASES)
def test_every_value_transform_matches_the_incumbent(hf):
    cfg, incumbent_cfg = F.configs(hf())
    got = hf_value_transforms(Model(cfg))
    want = incumbent_weights.hf_value_transforms(incumbent_cfg)
    assert got == want
    assert set(got.values()) == {ONES_TO_ZERO_CENTERED}
    assert VALUE_TRANSFORMS[ONES_TO_ZERO_CENTERED] == incumbent_weights.VALUE_TRANSFORMS[ONES_TO_ZERO_CENTERED]


@pytest.mark.parametrize("hf", CASES)
def test_every_hf_key_resolves_to_the_same_logical_tensors(hf):
    """Key by key through the public lookup, both directions of the packed tensors included."""
    cfg, incumbent_cfg = F.configs(hf())
    got, want = hf_dialect_map(Model(cfg)), incumbent_weights.hf_dialect_map(incumbent_cfg)
    keys = [key for _, key in want.renames]
    assert len(set(keys)) == len(keys), "the incumbent emits an HF key twice"
    for key in keys:
        assert hf_key_to_logical(key, got) == incumbent_weights.hf_key_to_logical(key, want), key
    assert hf_key_to_logical("model.visual.blocks.0.attn.qkv.weight", got) is None
    with pytest.raises(DialectError, match="unknown HF weight key"):
        hf_key_to_logical("model.language_model.layers.0.linear_attn.in_proj_qkvz.weight", got)


@pytest.mark.parametrize("hf", CASES)
def test_the_mapping_covers_every_tensor_of_the_model_exactly_once(hf):
    cfg, _ = F.configs(hf())
    model = Model(cfg)
    check_dialect_covers(model, hf_dialect_map(model))


# -- the sharp edges, named individually -----------------------------------------------------------


def test_the_gdn_out_norm_is_the_one_value_transform():
    """Sharp edge 2. HF stores a ONES-centred fp32 gamma; the model holds ``gamma - 1`` bf16.

    Every GDN row gets the transform and nothing else does -- in particular no decoder RMSNorm,
    whose checkpoint value is ALREADY zero-centred and must be copied as it is.
    """
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    transforms = hf_value_transforms(model)
    gdn_rows = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
    assert set(transforms) == {f"lm.layers.{i}.mixer.out_norm" for i in gdn_rows}
    assert len(gdn_rows) == 30 and not any(".pre_attn_norm" in n or ".q_norm" in n for n in transforms)
    # The MTP row mirrors a full-attention row here, so it contributes no transform.
    assert not any(n.startswith("mtp.") for n in transforms)


def test_a_row_holding_the_gamma_as_stored_gets_no_transform():
    """The transform is keyed on the component's OWN convention, so the two cannot disagree."""
    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    assert hf_value_transforms(model)
    for block in model.lm.layers:
        if hasattr(block.mixer, "out_norm_convention"):
            block.mixer.out_norm_convention = "gated_rms"  # holds gamma itself
    assert hf_value_transforms(model) == {}


def test_the_q_projection_carries_the_output_gate_per_head():
    """Sharp edge 5: ``gqa_grouped``, one head per group. A plain concat swaps q and gate."""
    cfg, _ = F.configs(F.real_hf())
    dmap = hf_dialect_map(Model(cfg))
    by_physical = {r.physical: r for r in dmap.recipes}
    recipe = by_physical["lm.layers.3.mixer.q_gate_packed"]
    assert recipe.interleave == "gqa_grouped"
    assert recipe.members == ("lm.layers.3.mixer.q", "lm.layers.3.mixer.gate")
    key = dict(dmap.renames)["lm.layers.3.mixer.q_gate_packed"]
    assert key == "model.language_model.layers.3.self_attn.q_proj.weight"


def test_the_gdn_in_projection_is_q_k_v_and_the_conv_segments_follow_it():
    """Sharp edge 6: q|k|v, and the three conv segments do NOT share a unit count."""
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    dmap = hf_dialect_map(model)
    by_physical = {r.physical: r for r in dmap.recipes}
    recipe = by_physical["lm.layers.0.mixer.qkv_packed"]
    assert recipe.interleave == "concat"
    assert recipe.members == tuple(f"lm.layers.0.mixer.{role}" for role in CONV_W_SEGMENTS)
    assert CONV_W_SEGMENTS == ("q", "k", "v")
    segments = model.lm.layers[0].mixer.tensor_axes()["conv_w"].segments
    assert segments == ((2048, 16), (2048, 16), (4096, 32))  # q and k count KEY heads, v VALUE heads
    assert sum(size for size, _ in segments) == model.lm.layers[0].mixer.conv_w.shape[0]
    assert len({units for _, units in segments}) == 2, "a uniform split would cut two boundaries wrong"


def test_the_experts_are_stacked_in_the_decoder_and_per_expert_under_mtp():
    """Sharp edge 7: both layouts feed the SAME logical per-expert tensors."""
    cfg, _ = F.configs(F.tiny_hf())
    dmap = hf_dialect_map(Model(cfg))
    renames = dict(dmap.renames)
    assert renames["lm.layers.0.mlp.experts.gate_up_packed"].endswith("mlp.experts.gate_up_proj")
    assert "mtp.0.layers.mlp.experts.gate_up_packed" not in renames
    assert renames["mtp.0.layers.mlp.experts.3.up"] == "mtp.layers.0.mlp.experts.3.up_proj.weight"
    gate_up = {r.physical: r for r in dmap.recipes}["lm.layers.0.mlp.experts.gate_up_packed"]
    assert gate_up.members[:4] == (
        "lm.layers.0.mlp.experts.0.gate",
        "lm.layers.0.mlp.experts.0.up",
        "lm.layers.0.mlp.experts.1.gate",
        "lm.layers.0.mlp.experts.1.up",
    )


def test_a_deeper_mtp_refuses_because_the_hf_glue_names_carry_no_depth():
    """Sharp edge 8. The refusal is the dialect's, not a shape error three layers down."""
    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.mtp.append(model.mtp[0])
    with pytest.raises(DialectError, match="carry no depth"):
        hf_dialect_map(model)


def test_the_map_refuses_to_be_derived_from_an_expert_parallel_rank():
    """The map is the global CHECKPOINT's; a pruned rank would report full coverage of half a model."""
    from isoexec.schema import Axis, Placement

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    one = Axis(1, 0, None)
    ep = Placement(
        tp=one, ep=Axis(2, 1, F.GROUP), dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8
    )
    F.place(model, ep)
    assert len(model.lm.layers[0].mlp.experts) == 4  # this rank's half of the eight
    with pytest.raises(DialectError, match="must be derived from the unplaced"):
        hf_dialect_map(model)
