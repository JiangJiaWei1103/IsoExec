"""PROOF 3 (L0, CPU): this folder's checkpoint mapping is the incumbent's, key for key.

The driver and the shared cases are :mod:`isoexec.models.tests._ported_weights`. The real
MiMo-7B-RL compares 435 renames, 0 recipes and 0 transforms.

Two of the three lists are EMPTY here, and the emptiness is the finding: MiMo packs nothing and
transforms nothing, so this folder's ``weights.py`` is a rename table and the shared loader supplies
the rest. The cases below therefore spend their effort on the two things MiMo does have that Qwen
does not -- the biases, and the sixteen MTP keys the loader drops by name.
"""

from __future__ import annotations

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.mimo_7b import weights as incumbent_weights
from isoexec.models.mimo_7b import Model
from isoexec.models.mimo_7b.component_weights import check_dialect_covers
from isoexec.models.mimo_7b.component_weights import hf_dialect_map
from isoexec.models.mimo_7b.component_weights import hf_key_to_logical
from isoexec.models.mimo_7b.component_weights import hf_value_transforms
from isoexec.models.mimo_7b.component_weights import (
    EXCLUDED_MTP_KEYS,
    EXCLUDED_MTP_ROLES,
    PACKING_NOTES,
    VALUE_TRANSFORMS,
)
from isoexec.models.tests._ported_weights import (  # noqa: F401  (the cases this folder owes)
    Dialect,
    test_every_rename_pair_matches_the_incumbent_in_order,
    test_the_mapping_covers_every_tensor_of_the_model_exactly_once,
)

from . import _fixtures as F

DIALECT = Dialect(F, Model, hf_dialect_map, hf_key_to_logical, hf_value_transforms, check_dialect_covers,
                  incumbent_weights)


@pytest.fixture(params=[pytest.param("tiny_hf", id="tiny_mimo"), pytest.param("real_hf", id="mimo_7b_rl")])
def hf(request):
    """This folder's two checkpoints, which every mapping case runs against."""
    return getattr(F, request.param)()


def test_every_packing_recipe_matches_the_incumbent_in_order(hf):
    """Both are empty, and that is the statement: MiMo has no packed checkpoint tensor."""
    got, want = DIALECT.pair(hf)
    assert got.recipes == want.recipes == ()
    assert PACKING_NOTES == {}


def test_every_value_transform_matches_the_incumbent(hf):
    """Both are empty. The plain-gamma norm is NOT a transform -- see weights.py sharp edge 1."""
    got, want = DIALECT.transforms(hf)
    assert got == want == {}
    assert VALUE_TRANSFORMS == {}


def test_every_hf_key_resolves_to_the_same_logical_tensors(hf):
    """Key by key through the public lookup, including the sixteen keys both sides DROP."""
    got, want = DIALECT.every_key_resolves(hf)
    for key in sorted(EXCLUDED_MTP_KEYS):
        assert hf_key_to_logical(key, got) is None, key
        assert incumbent_weights.hf_key_to_logical(key, want) is None, key


# -- the sharp edges, named individually -----------------------------------------------------------


def test_the_mtp_exclusion_is_a_closed_allowlist_and_not_a_prefix():
    """Sharp edge 2, and the one place MiMo's MTP policy is more work than Qwen3.5's.

    Sixteen exact keys are dropped. A seventeenth tensor under the SAME prefix refuses, because
    "the MTP head we decided not to hold" and "a tensor nobody has looked at" are different
    statements and only one of them is safe to ignore.
    """
    cfg, _ = F.configs(F.real_hf())
    dmap = hf_dialect_map(Model(cfg))
    assert len(EXCLUDED_MTP_ROLES) == len(EXCLUDED_MTP_KEYS) == 16
    assert all(key.startswith("model.mtp_layers.0.") for key in EXCLUDED_MTP_KEYS)
    assert hf_key_to_logical("model.mtp_layers.0.input_proj.weight", dmap) is None
    for key in (
        "model.mtp_layers.0.unknown.weight",
        "model.mtp_layers.1.input_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
    ):
        with pytest.raises(DialectError, match="unknown HF weight key"):
            hf_key_to_logical(key, dmap)
    # And none of the dropped keys leaked into the map as a rename.
    assert not (set(EXCLUDED_MTP_KEYS) & {key for _, key in dmap.renames})


def test_the_biases_are_ordinary_renames_beside_their_projections():
    """Sharp edge 3. Three more names per row than any Qwen3.5 row has, and no recipe for them."""
    cfg, _ = F.configs(F.real_hf())
    renames = dict(hf_dialect_map(Model(cfg)).renames)
    for role in ("q", "k", "v"):
        assert renames[f"lm.layers.7.mixer.{role}"] == f"model.layers.7.self_attn.{role}_proj.weight"
        assert renames[f"lm.layers.7.mixer.{role}_bias"] == f"model.layers.7.self_attn.{role}_proj.bias"
    assert "lm.layers.7.mixer.o_bias" not in renames  # o_proj carries none on this architecture


def test_the_head_rename_is_emitted_because_this_checkpoint_unties():
    """Sharp edge 4: a tie is one Parameter under two names, and this file says so by omission."""
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    renames = dict(hf_dialect_map(model).renames)
    assert renames["lm.head.weight"] == "lm_head.weight"
    assert renames["lm.embed.weight"] == "model.embed_tokens.weight"
    assert not model.lm.head.tied


def test_a_gated_or_qk_normed_row_refuses_rather_than_borrowing_these_names():
    """``q_proj`` is q ALONE in this dialect. A row that gated its output would hide the gate in the
    same tensor (the Qwen3.5 dialect's ``q_gate_packed``), so emitting these names for one would map
    the gate's rows onto q -- correct numbers from the wrong bytes."""
    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    model.lm.layers[0].mixer.out_gate = "sigmoid"
    with pytest.raises(DialectError, match="gates its output"):
        hf_dialect_map(model)
    model.lm.layers[0].mixer.out_gate = None
    model.lm.layers[0].mixer.qk_norm = "rms_zero_centered"
    with pytest.raises(DialectError, match="q/k norm"):
        hf_dialect_map(model)


def test_a_row_that_held_a_zero_centered_gamma_refuses_rather_than_loading_plain_bytes():
    """Sharp edge 1 in the one direction this file CAN police.

    The bytes are copied unchanged, so a row whose component held the OTHER convention would load a
    plain-gamma checkpoint into a ``(1 + w)`` kernel and be off by exactly one, everywhere, with no
    shape or dtype to notice. ``hf_value_transforms`` walks the model and refuses instead.
    """
    cfg, _ = F.configs(F.tiny_hf())
    model = Model(cfg)
    assert hf_value_transforms(model) == {}
    model.lm.layers[1].pre_mlp_norm.convention = "rms_zero_centered"
    with pytest.raises(DialectError, match="sharp edge 1"):
        hf_value_transforms(model)
