"""PROOF 3 (L0, CPU): this folder's checkpoint mapping is the incumbent's, key for key.

The FULL mapping is compared, not a sample: every rename pair in order, every packing recipe in
order, and every value transform -- for the tiny synthetic checkpoint and for the real
GLM-4.7-Flash (9491 renames, 0 recipes, 0 transforms), plus the 212 auxiliary keys both sides drop.
The order matters for the same reason the inventory's does: it is what the deployment digest covers.

The mapping is derived from the constructed MODEL here and from a ``ModelConfig`` there, so equality
says the module tree and the layer table name the same checkpoint -- which is the half of the port
that a forward comparison cannot see. A wrong HF name does not produce wrong numbers; it produces
correct numbers computed from the wrong bytes, or a silent coverage hole.

Two of the three lists are EMPTY here, and the emptiness is the finding: GLM packs nothing and
transforms nothing, so this folder's ``weights.py`` is a rename table plus an exclusion set, and the
shared loader supplies the rest. The cases below therefore spend their effort on what GLM does have
that the other ported families do not -- the MLA projection names, the correction bias, the two MLP
kinds in one decoder, and the 212 keys the loader drops by name.
"""

from __future__ import annotations

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.glm4_7_flash import weights as incumbent_weights
from isoexec.models.glm4_7_flash_experimental import (
    Model,
    check_dialect_covers,
    excluded_mtp_keys,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)
from isoexec.models.glm4_7_flash_experimental.weights import (
    MLA_ROLES,
    MTP_BRIDGE_ROLES,
    PACKING_NOTES,
    VALUE_TRANSFORMS,
)

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_glm"), pytest.param(F.real_hf, id="glm4_7_flash")]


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
    """Both are empty, and that is the statement: GLM has no packed checkpoint tensor.

    Worth saying out loud because the two other MoE ports in the fleet DO pack -- Qwen3.5 stacks its
    routed experts into a 3-D cube and hides the attention output gate inside ``q_proj`` -- and the
    absence here is a property of this checkpoint, not of the tier.
    """
    got, want = _both(hf())
    assert got.recipes == want.recipes == ()
    assert PACKING_NOTES == {}


@pytest.mark.parametrize("hf", CASES)
def test_every_value_transform_matches_the_incumbent(hf):
    """Both are empty. The plain-gamma norms are NOT a transform -- see weights.py sharp edge 1."""
    cfg, incumbent_cfg = F.configs(hf())
    got = hf_value_transforms(Model(cfg))
    want = incumbent_weights.hf_value_transforms(incumbent_cfg)
    assert got == want == {}
    assert VALUE_TRANSFORMS == {}


@pytest.mark.parametrize("hf", CASES)
def test_every_hf_key_resolves_to_the_same_logical_tensors(hf):
    """Key by key through the public lookup, including every key both sides DROP."""
    cfg, incumbent_cfg = F.configs(hf())
    got, want = hf_dialect_map(Model(cfg)), incumbent_weights.hf_dialect_map(incumbent_cfg)
    keys = [key for _, key in want.renames]
    assert len(set(keys)) == len(keys), "the incumbent emits an HF key twice"
    for key in keys:
        assert hf_key_to_logical(key, got) == incumbent_weights.hf_key_to_logical(key, want), key
    dropped = excluded_mtp_keys(got)
    assert dropped, "the drop set is empty, so the loop below proves nothing"
    for key in sorted(dropped):
        assert hf_key_to_logical(key, got) is None, key
        assert incumbent_weights.hf_key_to_logical(key, want) is None, key


@pytest.mark.parametrize("hf", CASES)
def test_the_mapping_covers_every_tensor_of_the_model_exactly_once(hf):
    cfg, _ = F.configs(hf())
    model = Model(cfg)
    check_dialect_covers(model, hf_dialect_map(model))


# -- the sharp edges, named individually -----------------------------------------------------------


def test_the_mla_projection_names_are_the_low_rank_ones_and_there_is_no_k_or_v_proj():
    """Sharp edge 5. ``q_a``/``q_b`` and ``kv_a_proj_with_mqa``/``kv_b`` are the four projections.

    A grouped-query dialect's ``k_proj`` and ``v_proj`` do not exist in this checkpoint at all, and
    ``kv_a_proj_with_mqa`` writes ``[c_kv | k_pe]`` as ONE tensor -- so a map that reached for the
    GQA names would leave four projections with no source and claim two that are not there.
    """
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    assert tuple(MLA_ROLES) == ("q_down", "q_norm", "q_up", "kv_down", "kv_norm", "kv_up", "o")
    for role, name in MLA_ROLES.items():
        assert renames[f"lm.layers.7.mixer.{role}"] == f"model.layers.7.self_attn.{name}.weight"
    assert not [key for key in renames.values() if key.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight"))]


def test_the_correction_bias_is_an_ordinary_rename_beside_the_router():
    """Sharp edge 2. It is a synced buffer on this tier and a parameter on the incumbent, and the
    CHECKPOINT does not care: one key, one logical name, on both sides."""
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    renames = dict(hf_dialect_map(model).renames)
    assert renames["lm.layers.1.mlp.router.weight"] == "model.layers.1.mlp.gate.weight"
    assert renames["lm.layers.1.mlp.router.expert_bias"] == "model.layers.1.mlp.gate.e_score_correction_bias"
    # The DENSE row has neither, because it has no router.
    assert "lm.layers.0.mlp.router.weight" not in renames
    # ... and the coverage check reads the buffer half of the inventory, which is where it lives.
    from isoexec.nn import inventory

    assert "lm.layers.1.mlp.router.expert_bias" in inventory(model).buffers


def test_the_two_mlp_kinds_get_the_two_different_name_sets():
    """The dense row's ``mlp.gate_proj`` and the mixture row's ``mlp.gate`` are ONE path segment
    apart and are different tensors: the first is an fc1 projection, the second is the ROUTER."""
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    assert renames["lm.layers.0.mlp.gate"] == "model.layers.0.mlp.gate_proj.weight"
    assert renames["lm.layers.1.mlp.router.weight"] == "model.layers.1.mlp.gate.weight"
    assert renames["lm.layers.1.mlp.experts.63.down"] == "model.layers.1.mlp.experts.63.down_proj.weight"
    assert renames["lm.layers.1.mlp.shared.up"] == "model.layers.1.mlp.shared_experts.up_proj.weight"
    assert "lm.layers.1.mlp.shared.expert_gate" not in renames  # GLM's shared expert is ungated


def test_the_mtp_exclusion_is_exact_and_derived_from_the_last_decoder_row():
    """Sharp edge 3: 212 keys on the released checkpoint, and a 213th refuses.

    Derived rather than listed, because the set is a function of the row and 64 experts wide. What
    it shares with MiMo's hand-written sixteen is that it is EXACT: nothing matches by prefix, so a
    key under ``model.layers.47.`` the set does not contain is refused like any other unknown key.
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
    """``self_attn.q_a_proj`` means a low-rank query projection and nothing else.

    A grouped-query mixer put in this decoder would have a ``q``, a ``k`` and a ``v``; emitting
    these seven names for it would map the wrong bytes onto the wrong tensors and leave the rest
    uncovered, so the dialect refuses by name instead.
    """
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
    """Sharp edge 1 in the one direction this file CAN police, at all three kinds of norm site.

    The bytes are copied unchanged, so a component that held the OTHER convention would load a
    plain-gamma checkpoint into a ``(1 + w)`` kernel and be off by exactly one, everywhere, with no
    shape or dtype to notice. ``hf_value_transforms`` walks the model and refuses instead -- and it
    walks the MLA mixer's latent norms too, which is a site no other ported family has.
    """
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
    """The map is the global CHECKPOINT's; a pruned rank would report full coverage of half a model."""
    from isoexec.schema import Axis, Placement

    from isoexec.nn import place

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    one = Axis(1, 0, None)
    ep = Placement(tp=one, ep=Axis(2, 1, F.GROUP), dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)
    place(model, ep)
    assert len(model.lm.layers[1].mlp.experts) == 2  # this rank's half of the four
    with pytest.raises(DialectError, match="must be derived from the unplaced"):
        hf_dialect_map(model)


def test_a_non_mla_mixer_refuses_in_the_value_transform_walk_too():
    """The other walk over the rows, so a swapped mixer cannot pass HALF this file's checks.

    ``hf_dialect_map`` refuses a non-MLA mixer because it has no names for it; this one refuses
    because it cannot say what that mixer's gammas are, and therefore cannot say whether the
    checkpoint's bytes mean what it would read them to mean.
    """
    from isoexec.nn import Attention

    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[0].mixer = Attention(hidden=cfg.hidden, heads=2, kv_heads=2, head_dim=8, rope_theta=1e6)
    with pytest.raises(DialectError, match="is not an MLA row"):
        hf_value_transforms(model)
