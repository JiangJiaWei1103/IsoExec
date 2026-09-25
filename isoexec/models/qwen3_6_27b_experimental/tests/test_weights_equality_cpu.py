"""PROOF 3 (L0, CPU): this checkpoint's mapping is the incumbent's, key for key.

The FULL mapping is compared, not a sample: every rename pair in order, every packing recipe in
order, and every value transform -- for the tiny dense synthetic and for the real Qwen3.6-27B (866
renames, 65 recipes, 48 transforms). The order matters for the same reason the inventory's does: it
is what the deployment digest covers.

The mapping is derived from the constructed MODEL here and from a ``ModelConfig`` there, so equality
says the module tree and the layer table name the same checkpoint -- which is the half of the port
that a forward comparison cannot see. A wrong HF name does not produce wrong numbers; it produces
correct numbers computed from the wrong bytes, or a silent coverage hole.

The gate is not a rename of its own: ``q_proj`` carries q AND the gate per head, and the recipe
that splits them is ``gqa_grouped`` with one head per group. That is the family's sharp edge 5 and
it is unchanged by the 27B declaring a different gate FUNCTION -- the packing is where the gate's
rows live, and the function is what runs over them.
"""

from __future__ import annotations

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_experimental.weights import DENSE_MLP_ROLES, ONES_TO_ZERO_CENTERED
from isoexec.models.qwen3_6_27b_experimental import (
    Model,
    check_dialect_covers,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_dense_swish"), pytest.param(F.real_hf, id="qwen3_6_27b")]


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
    """One recipe per row and none of the MLP: the GDN rows' q|k|v and the attention rows' q|gate."""
    cfg, _ = F.configs(hf())
    got, want = _both(hf())
    assert len(got.recipes) == len(want.recipes)
    for i, (a, b) in enumerate(zip(got.recipes, want.recipes)):
        assert a == b, f"recipe {i}:\n got: {a}\nwant: {b}"
    assert got.recipes == want.recipes
    assert len(got.recipes) == cfg.num_layers + cfg.mtp_depth
    assert not [r for r in got.recipes if ".mlp." in r.physical]


@pytest.mark.parametrize("hf", CASES)
def test_every_value_transform_matches_the_incumbent(hf):
    """The GDN gated out-norm, and only it: one transform per linear row."""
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


# -- the names this checkpoint has, and the one it does NOT have for its gate ----------------------


def test_the_dense_mlp_is_three_plain_renames_and_no_router_key_is_emitted():
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    for role in DENSE_MLP_ROLES:
        assert renames[f"lm.layers.7.mlp.{role}"] == f"model.language_model.layers.7.mlp.{role}_proj.weight"
    assert not [key for key in renames.values() if key.endswith("mlp.gate.weight")]
    assert not [name for name in renames if ".mlp.experts." in name or ".mlp.shared." in name]


def test_the_output_gate_has_no_rename_of_its_own_because_q_proj_carries_it():
    """Sharp edge 5, on the member whose gate FUNCTION is the odd one.

    The swish gate reads exactly the rows the sigmoid gate would: ``q_proj`` is
    ``[heads * head_dim * 2, H]`` and the recipe splits it per head into q then gate. So this file
    is IDENTICAL between the 9B and the 27B -- the delta is in what executes over the bytes, not in
    which bytes are loaded -- and that is worth asserting here rather than discovering it in
    ``test_resolved_ops_cpu.py``.
    """
    cfg, _ = F.configs(F.real_hf())
    dmap = hf_dialect_map(Model(cfg))
    renames = dict(dmap.renames)
    assert "lm.layers.3.mixer.gate" not in renames  # not a key of its own
    recipe = {r.physical: r for r in dmap.recipes}["lm.layers.3.mixer.q_gate_packed"]
    assert recipe.interleave == "gqa_grouped"
    assert recipe.members == ("lm.layers.3.mixer.q", "lm.layers.3.mixer.gate")
    assert renames["lm.layers.3.mixer.q_gate_packed"] == "model.language_model.layers.3.self_attn.q_proj.weight"


def test_the_map_is_the_same_rows_as_the_sigmoid_sibling_at_the_same_geometry():
    """The 9B's tiny and the 27B's tiny differ only in the gate function, so their maps are equal.

    Which is the statement that nothing about the gate function reaches the checkpoint mapping --
    and therefore that no loader, exporter or digest of the WEIGHTS can tell a correct 27B from one
    running the 3.5 gate. That job belongs entirely to the execution record.
    """
    from isoexec.models.qwen3_5_9b_experimental.tests import _fixtures as NineB

    swish, _ = F.configs(F.tiny_hf())
    sigmoid, _ = NineB.configs(NineB.tiny_hf())
    assert hf_dialect_map(Model(swish)) == hf_dialect_map(Model(sigmoid))
    assert hf_value_transforms(Model(swish)) == hf_value_transforms(Model(sigmoid))
