"""Ordered checkpoint rename, packing and value-transform parity for GLM-4.7-Flash. Plain-gamma
latent norms, interleaved rotary lanes and selection-only router bias are preserved.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.glm4_7_flash import weights as incumbent_weights
from isoexec.models.glm4_7_flash import Model
from isoexec.models.glm4_7_flash.component_weights import check_dialect_covers
from isoexec.models.glm4_7_flash.component_weights import excluded_mtp_keys
from isoexec.models.glm4_7_flash.component_weights import hf_dialect_map
from isoexec.models.glm4_7_flash.component_weights import hf_key_to_logical
from isoexec.models.glm4_7_flash.component_weights import hf_value_transforms
from isoexec.models.glm4_7_flash.component_weights import (
    MLA_ROLES,
    MTP_BRIDGE_ROLES,
    PACKING_NOTES,
    VALUE_TRANSFORMS,
)
from isoexec.models.tests._ported_weights import (  # noqa: F401  (the cases this folder owes)
    Dialect,
    test_every_rename_pair_matches_the_incumbent_in_order,
    test_the_mapping_covers_every_tensor_of_the_model_exactly_once,
)

from isoexec.models.glm4_7_flash.tests.components import _fixtures as F

DIALECT = Dialect(F, Model, hf_dialect_map, hf_key_to_logical, hf_value_transforms, check_dialect_covers,
                  incumbent_weights)


@pytest.fixture(params=[pytest.param("tiny_hf", id="tiny_glm"), pytest.param("real_hf", id="glm4_7_flash")])
def hf(request):
    """This folder's two checkpoints, which every mapping case runs against."""
    return getattr(F, request.param)()


def test_every_packing_recipe_matches_the_incumbent_in_order(hf):
    """Compare packing recipes as an ordered sequence, including families with no packed tensors."""
    got, want = DIALECT.pair(hf)
    assert got.recipes == want.recipes == ()
    assert PACKING_NOTES == {}


def test_every_value_transform_matches_the_incumbent(hf):
    """Both are empty. The plain-gamma norms are not a transform -- see the checkpoint mapping."""
    got, want = DIALECT.transforms(hf)
    assert got == want == {}
    assert VALUE_TRANSFORMS == {}


def test_every_hf_key_resolves_to_the_same_logical_tensors(hf):
    """Key by key through the public lookup, including every key both sides drop."""
    got, want = DIALECT.every_key_resolves(hf)
    dropped = excluded_mtp_keys(got)
    assert dropped, "the drop set is empty, so the loop below proves nothing"
    for key in sorted(dropped):
        assert hf_key_to_logical(key, got) is None, key
        assert incumbent_weights.hf_key_to_logical(key, want) is None, key




def test_the_mla_projection_names_are_the_low_rank_ones_and_there_is_no_k_or_v_proj():
    """Require low-rank MLA names and one concatenated c_kv/k_pe tensor, with no GQA k_proj or
    v_proj.
    """
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    assert tuple(MLA_ROLES) == ("q_down", "q_norm", "q_up", "kv_down", "kv_norm", "kv_up", "o")
    for role, name in MLA_ROLES.items():
        assert renames[f"lm.layers.7.mixer.{role}"] == f"model.layers.7.self_attn.{name}.weight"
    assert not [key for key in renames.values() if key.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight"))]


def test_the_correction_bias_is_an_ordinary_rename_beside_the_router():
    """It is a synced buffer on this tier and a parameter on the incumbent, and the
    checkpoint does not care: one key, one logical name, on both sides."""
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    renames = dict(hf_dialect_map(model).renames)
    assert renames["lm.layers.1.mlp.router.weight"] == "model.layers.1.mlp.gate.weight"
    assert renames["lm.layers.1.mlp.router.expert_bias"] == "model.layers.1.mlp.gate.e_score_correction_bias"
    # The dense row has neither, because it has no router.
    assert "lm.layers.0.mlp.router.weight" not in renames
    # ... and the coverage check reads the buffer half of the inventory, which is where it lives.
    from isoexec.nn import inventory

    assert "lm.layers.1.mlp.router.expert_bias" in inventory(model).buffers


def test_the_two_mlp_kinds_get_the_two_different_name_sets():
    """The dense row's ``mlp.gate_proj`` and the mixture row's ``mlp.gate`` are one path segment
    apart and are different tensors: the first is an fc1 projection, the second is the router."""
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    assert renames["lm.layers.0.mlp.gate"] == "model.layers.0.mlp.gate_proj.weight"
    assert renames["lm.layers.1.mlp.router.weight"] == "model.layers.1.mlp.gate.weight"
    assert renames["lm.layers.1.mlp.experts.63.down"] == "model.layers.1.mlp.experts.63.down_proj.weight"
    assert renames["lm.layers.1.mlp.shared.up"] == "model.layers.1.mlp.shared_experts.up_proj.weight"
    assert "lm.layers.1.mlp.shared.expert_gate" not in renames  # GLM's shared expert is ungated


def test_the_mtp_exclusion_is_exact_and_derived_from_the_last_decoder_row():
    """Derive the auxiliary decoder vocabulary plus bridge keys; reject additional keys under the
    same prefix.
    """
    cfg, _ = F.configs(F.real_hf())
    dmap = hf_dialect_map(Model(cfg))
    dropped = excluded_mtp_keys(dmap)
    assert len(dropped) == 212
    assert all(key.startswith("model.layers.47.") for key in dropped)
    # The mirrored decoder vocabulary, plus the six bridge tensors that are the head's own.
    assert {f"model.layers.47.{role}" for role in MTP_BRIDGE_ROLES} <= dropped
    assert "model.layers.47.self_attn.kv_b_proj.weight" in dropped
    assert "model.layers.47.mlp.experts.63.down_proj.weight" in dropped
    assert hf_key_to_logical("model.layers.47.eh_proj.weight", dmap) is None
    for key in (
        "model.layers.47.unknown.weight",
        "model.layers.48.eh_proj.weight",
        "model.layers.46.self_attn.q_proj.weight",
    ):
        with pytest.raises(DialectError, match="unknown HF weight key"):
            hf_key_to_logical(key, dmap)
    # And none of the dropped keys leaked into the map as a rename.
    assert not (dropped & {key for _, key in dmap.renames})


def test_the_drop_set_follows_the_decoder_depth_rather_than_being_written_down():
    """The reason it is derived: shrink the decoder and the head moves with it."""
    tiny = hf_dialect_map(Model(F.configs(F.tiny_hf())[0]))
    real = hf_dialect_map(Model(F.configs(F.real_hf())[0]))
    assert all(key.startswith("model.layers.2.") for key in excluded_mtp_keys(tiny))
    assert all(key.startswith("model.layers.47.") for key in excluded_mtp_keys(real))
    assert len(excluded_mtp_keys(tiny)) == 32  # 4 experts wide instead of 64


def test_a_gqa_row_refuses_rather_than_borrowing_the_mla_names():
    """Reject a GQA mixer because MLA checkpoint keys cannot cover its parameters."""
    from isoexec.nn import Attention

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[0].mixer = Attention(hidden=cfg.hidden, heads=2, kv_heads=2, head_dim=8, rope_theta=1e6)
    with pytest.raises(DialectError, match="no HF names for mixer"):
        hf_dialect_map(model)


def test_a_gated_shared_expert_refuses_because_no_glm_checkpoint_ships_the_tensor():
    from isoexec.nn import MoE

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[1].mlp = MoE(
        hidden=cfg.hidden,
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        intermediate=cfg.expert_intermediate,
        routing="sigmoid_noaux_bias_select",
        shared_intermediate=cfg.shared_intermediate,
        shared_expert_gate=True,
    )
    with pytest.raises(DialectError, match="shared expert carries a sigmoid gate"):
        hf_dialect_map(model)


def test_a_row_that_held_a_zero_centered_gamma_refuses_rather_than_loading_plain_bytes():
    """Reject zero-centered component gammas when the checkpoint stores plain gamma unchanged."""
    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    assert hf_value_transforms(model) == {}
    model.lm.layers[1].pre_mlp_norm.convention = "rms_zero_centered"
    with pytest.raises(DialectError, match="sharp edge 1"):
        hf_value_transforms(model)
    model.lm.layers[1].pre_mlp_norm.convention = "rms"
    model.lm.layers[0].mixer.norm_convention = "rms_zero_centered"
    with pytest.raises(DialectError, match="latent gammas"):
        hf_value_transforms(model)
    model.lm.layers[0].mixer.norm_convention = "rms"
    model.lm.final_norm.convention = "rms_zero_centered"
    with pytest.raises(DialectError, match="lm.final_norm"):
        hf_value_transforms(model)


def test_the_map_refuses_to_be_derived_from_an_expert_parallel_rank():
    """The map is the global checkpoint's; a pruned rank would report full coverage of half a model."""
    from isoexec.schema import Axis, Placement

    from isoexec.nn import place

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    one = Axis(1, 0, None)
    ep = Placement(tp=one, ep=Axis(2, 1, F.GROUP), dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)
    place(model, ep, op_table=OpTable(mode="reference"))
    assert len(model.lm.layers[1].mlp.experts) == 2  # this rank's half of the four
    with pytest.raises(DialectError, match="must be derived from the unplaced"):
        hf_dialect_map(model)


def test_a_non_mla_mixer_refuses_in_the_value_transform_walk_too():
    """Both name mapping and convention validation must reject a substituted non-MLA mixer."""
    from isoexec.nn import Attention

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[0].mixer = Attention(hidden=cfg.hidden, heads=2, kv_heads=2, head_dim=8, rope_theta=1e6)
    with pytest.raises(DialectError, match="is not an MLA row"):
        hf_value_transforms(model)
