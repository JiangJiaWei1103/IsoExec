"""PROOF 3 (L0, CPU): this checkpoint's mapping is the incumbent's, key for key.

The FULL mapping is compared, not a sample: every rename pair in order, every packing recipe in
order, and every value transform -- for the tiny dense synthetic and for the real Qwen3.5-9B (442
renames, 33 recipes, 24 transforms). The order matters for the same reason the inventory's does: it
is what the deployment digest covers.

The mapping is derived from the constructed MODEL here and from a ``ModelConfig`` there, so equality
says the module tree and the layer table name the same checkpoint -- which is the half of the port
that a forward comparison cannot see. A wrong HF name does not produce wrong numbers; it produces
correct numbers computed from the wrong bytes, or a silent coverage hole.

This folder authors no ``weights.py``: the map is the family's, walked over a model built from THIS
config. The cases below therefore spend their effort on the two places that walk can only get wrong
HERE -- the dense MLP's three names, which the 35B-A3B never emits, and the recipe list, which is
33 rows on the 9B where it is 121 on the 35B-A3B because a dense row packs nothing.
"""

from __future__ import annotations

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_experimental.weights import DENSE_MLP_ROLES, ONES_TO_ZERO_CENTERED
from isoexec.models.qwen3_5_9b_experimental import (
    Model,
    check_dialect_covers,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_dense"), pytest.param(F.real_hf, id="qwen3_5_9b")]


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
    """The recipes are the GDN rows' q|k|v and the attention rows' q|gate, and NOTHING of the MLP.

    On the 35B-A3B this list also carries two recipes per row for the stacked expert cube; a dense
    row has no packed tensor at all, so the count here is exactly one per GDN row plus one per
    attention row. Asserting that decomposition is what keeps "the lists are equal" from passing on
    two tables that are both missing the same rows.
    """
    cfg, _ = F.configs(hf())
    got, want = _both(hf())
    assert len(got.recipes) == len(want.recipes)
    for i, (a, b) in enumerate(zip(got.recipes, want.recipes)):
        assert a == b, f"recipe {i}:\n got: {a}\nwant: {b}"
    assert got.recipes == want.recipes
    # One per decoder row plus one for the MTP row's mirrored mixer; no MLP recipe anywhere.
    assert len(got.recipes) == cfg.num_layers + cfg.mtp_depth
    assert not [r for r in got.recipes if ".mlp." in r.physical]


@pytest.mark.parametrize("hf", CASES)
def test_every_value_transform_matches_the_incumbent(hf):
    """The GDN gated out-norm, and only it: one transform per linear row, none on a dense MLP."""
    cfg, incumbent_cfg = F.configs(hf())
    got = hf_value_transforms(Model(cfg))
    want = incumbent_weights.hf_value_transforms(incumbent_cfg)
    assert got == want
    assert set(got.values()) == {ONES_TO_ZERO_CENTERED}
    linear = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
    assert set(got) == {f"lm.layers.{i}.mixer.out_norm" for i in linear}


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
        hf_key_to_logical("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", got)


@pytest.mark.parametrize("hf", CASES)
def test_the_mapping_covers_every_tensor_of_the_model_exactly_once(hf):
    cfg, _ = F.configs(hf())
    model = Model(cfg)
    check_dialect_covers(model, hf_dialect_map(model))


# -- the names this checkpoint has and the base member does not ------------------------------------


def test_the_dense_mlp_is_three_plain_renames_and_no_router_key_is_emitted():
    """The 9B's whole delta in the rename table, named.

    ``mlp.gate_proj`` is the dense fc1 gate here; on the 35B-A3B the key ``mlp.gate.weight`` is the
    ROUTER, one path segment away and a different tensor entirely. A map that emitted the mixture's
    names for a dense row would claim a router that does not exist and leave three projections with
    no source -- ``check_dialect_covers`` above is the line that refuses it, and this is the line
    that says which three.
    """
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    assert DENSE_MLP_ROLES == ("gate", "up", "down")
    for role in DENSE_MLP_ROLES:
        assert renames[f"lm.layers.7.mlp.{role}"] == f"model.language_model.layers.7.mlp.{role}_proj.weight"
    assert not [key for key in renames.values() if key.endswith("mlp.gate.weight")]
    assert not [name for name in renames if ".mlp.experts." in name or ".mlp.shared." in name]
    # The MTP row mirrors the last decoder row, dense MLP included, under the MTP prefix.
    assert renames["mtp.0.layers.mlp.down"] == "mtp.layers.0.mlp.down_proj.weight"


def test_a_row_built_with_the_family_s_other_mlp_would_name_the_other_tensors():
    """The map reads the MODULE, so the two MLP kinds cannot be confused by a config field.

    Swapping one row's ``mlp`` for the mixture the 35B-A3B runs changes the names this file emits
    for that row -- which is the statement that ``_block_rows`` dispatches on what the row IS, and
    not on a second reading of the checkpoint beside the model that was built from it.
    """
    from isoexec.nn import MoE

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[0].mlp = MoE(hidden=cfg.hidden, num_experts=4, top_k=2, intermediate=64, shared_intermediate=64)
    renames = dict(hf_dialect_map(model).renames)
    assert renames["lm.layers.0.mlp.router.weight"] == "model.language_model.layers.0.mlp.gate.weight"
    assert "lm.layers.0.mlp.gate" not in renames
    assert renames["lm.layers.1.mlp.gate"] == "model.language_model.layers.1.mlp.gate_proj.weight"


def test_an_mlp_kind_this_dialect_has_no_names_for_refuses_rather_than_guessing():
    from torch import nn

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[0].mlp = nn.Identity()
    with pytest.raises(DialectError, match="no HF names for mlp"):
        hf_dialect_map(model)
