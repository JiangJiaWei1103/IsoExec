"""Ordered checkpoint rename, packing and value-transform parity for Qwen3.5-9B. The shared family
importer selects dense MLPs and a sigmoid output gate.
"""

from __future__ import annotations

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_a3b.component_weights import DENSE_MLP_ROLES, ONES_TO_ZERO_CENTERED
from isoexec.models.qwen3_5_9b import Model
from isoexec.models.qwen3_5_35b_a3b.component_weights import check_dialect_covers
from isoexec.models.qwen3_5_35b_a3b.component_weights import hf_dialect_map
from isoexec.models.qwen3_5_35b_a3b.component_weights import hf_key_to_logical
from isoexec.models.qwen3_5_35b_a3b.component_weights import hf_value_transforms
from isoexec.models.tests._ported_weights import (  # noqa: F401  (the cases this folder owes)
    Dialect,
    assert_in_order,
    test_every_rename_pair_matches_the_incumbent_in_order,
    test_the_mapping_covers_every_tensor_of_the_model_exactly_once,
)

from isoexec.models.qwen3_5_9b.tests.components import _fixtures as F

DIALECT = Dialect(F, Model, hf_dialect_map, hf_key_to_logical, hf_value_transforms, check_dialect_covers,
                  incumbent_weights)


@pytest.fixture(params=[pytest.param("tiny_hf", id="tiny_dense"), pytest.param("real_hf", id="qwen3_5_9b")])
def hf(request):
    """This folder's two checkpoints, which every mapping case runs against."""
    return getattr(F, request.param)()


def test_every_packing_recipe_matches_the_incumbent_in_order(hf):
    """Compare packing recipes as an ordered sequence, including families with no packed tensors."""
    cfg, _ = F.configs(hf)
    got, want = DIALECT.pair(hf)
    assert_in_order(got.recipes, want.recipes, "recipe")
    # One per decoder row plus one for the MTP row's mirrored mixer; no MLP recipe anywhere.
    assert len(got.recipes) == cfg.num_layers + cfg.mtp_depth
    assert not [r for r in got.recipes if ".mlp." in r.physical]


def test_every_value_transform_matches_the_incumbent(hf):
    """The GDN gated out-norm, and only it: one transform per linear row, none on a dense MLP."""
    cfg, _ = F.configs(hf)
    got, want = DIALECT.transforms(hf)
    assert got == want
    assert set(got.values()) == {ONES_TO_ZERO_CENTERED}
    linear = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
    assert set(got) == {f"lm.layers.{i}.mixer.out_norm" for i in linear}


def test_every_hf_key_resolves_to_the_same_logical_tensors(hf):
    """Key by key through the public lookup, both directions of the packed tensors included."""
    got, _ = DIALECT.every_key_resolves(hf)
    assert hf_key_to_logical("model.visual.blocks.0.attn.qkv.weight", got) is None
    with pytest.raises(DialectError, match="unknown HF weight key"):
        hf_key_to_logical("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", got)




def test_the_dense_mlp_is_three_plain_renames_and_no_router_key_is_emitted():
    """Map dense gate/up/down tensors directly without expert packing or router keys."""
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
    """Derive the checkpoint map from the constructed MLP kind, including a deliberately swapped
    row.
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
