"""The importer: what it reads, what it refuses, and what it records about the MTP head it drops.

The config is the model's INPUT, so the cases here are about the boundary between a checkpoint this
folder has READ and one it is guessing at. An unknown architecture-relevant key refuses, a value
outside the pinned set refuses, and the HF dict is never mutated.

The one key that gets a section of its own is ``rope_interleave``, because the released config does
not state it and its absence is not a licence to pick: the native default is ``true``, the importer
records that it filled it in, and reading it the other way produces a model whose every shape and
name is right and whose generation is incoherent.
"""

from __future__ import annotations

import copy

import pytest

from isoexec.models.dialect import DialectError, UnknownHFKeyError
from isoexec.models.glm4_7_flash_experimental import GLMConfig, config_from_hf, import_hf, import_hf_report

from . import _fixtures as F


def test_the_real_checkpoint_imports_to_the_geometry_the_incumbent_reads():
    """Field for field against the incumbent's ``ModelConfig``, so the two cannot drift apart."""
    cfg, incumbent_cfg = F.configs(F.real_hf())
    assert isinstance(cfg, GLMConfig)
    dense_spec, dense_mlp = incumbent_cfg.layers[0]
    moe_spec, moe_mlp = incumbent_cfg.layers[1]
    assert cfg.model_id == incumbent_cfg.model_id == "glm4_7_flash/47x2048"
    assert cfg.hidden == incumbent_cfg.hidden
    assert (cfg.vocab, cfg.padded_vocab) == (incumbent_cfg.vocab, incumbent_cfg.padded_vocab)
    assert (cfg.rms_eps, cfg.tied_head) == (incumbent_cfg.rms_eps, incumbent_cfg.tied_head)
    assert cfg.num_layers == len(incumbent_cfg.layers)
    # The MLA row, whose spec is shared by every row on the incumbent side too.
    assert dense_spec == moe_spec
    assert cfg.heads == dense_spec.num_q_heads
    assert (cfg.q_lora_rank, cfg.kv_lora_rank) == (dense_spec.q_lora_rank, dense_spec.kv_lora_rank)
    assert (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim) == (
        dense_spec.qk_nope_head_dim,
        dense_spec.qk_rope_head_dim,
    )
    assert (cfg.v_head_dim, cfg.head_dim) == (dense_spec.v_head_dim, dense_spec.head_dim)
    assert (cfg.rope_theta, cfg.rope_style) == (dense_spec.rope_theta, dense_spec.rope_style)
    # The two MLPs and the boundary between them.
    assert not dense_mlp.is_moe and moe_mlp.is_moe
    assert cfg.first_k_dense == 1 and cfg.is_moe_row(1) and not cfg.is_moe_row(0)
    assert cfg.dense_intermediate == dense_mlp.intermediate_size
    assert cfg.expert_intermediate == moe_mlp.intermediate_size
    assert (cfg.num_experts, cfg.top_k) == (moe_mlp.num_experts, moe_mlp.top_k)
    assert cfg.shared_intermediate == moe_mlp.shared_intermediate
    assert cfg.routed_scale == moe_mlp.routed_scale
    assert moe_mlp.routing == "sigmoid_noaux_bias_select" and not moe_mlp.shared_expert_gate
    # And the norm convention, which is the one thing that makes GLM not a Qwen.
    assert incumbent_cfg.norm == "rms"


def test_the_rotary_lane_order_is_supplied_and_recorded_rather_than_guessed():
    """The released config omits ``rope_interleave``; the native default is ``true``.

    Three things are asserted: that the key really is absent from the shipped file, that the
    importer fills it with the native default and SAYS SO in the provenance, and that a config that
    states the other value is read the other way. A default that was not recorded would be
    indistinguishable from a checkpoint that had stated it, which is the difference between "we read
    this" and "we assumed this" -- and for this key that difference is the whole model.
    """
    raw = F.real_hf()
    assert "rope_interleave" not in raw
    cfg, report = import_hf_report(raw)
    assert cfg.rope_style == "interleaved"
    assert report["rope_interleave"] is True

    explicit_false = {**copy.deepcopy(raw), "rope_interleave": False}
    assert import_hf(explicit_false).rope_style == "neox"
    explicit_true = {**copy.deepcopy(raw), "rope_interleave": True}
    assert import_hf(explicit_true).rope_style == "interleaved"
    with pytest.raises(DialectError, match="not representable"):
        import_hf({**copy.deepcopy(raw), "rope_interleave": "pairs"})


def test_the_report_records_the_mtp_head_it_drops():
    """The exclusion is a DECISION, so it is in the provenance record rather than being a silence.

    Recorded at depth 0 too: "this checkpoint ships no MTP head" and "this checkpoint's MTP head was
    dropped" are different facts about a deployment and must be told apart.
    """
    cfg, report = import_hf_report(F.real_hf())
    assert cfg.declared_mtp_depth == 1
    assert "MTP training is unsupported" in report["num_nextn_predict_layers"]
    assert "excluded by name" in report["num_nextn_predict_layers"]
    assert "rms" in report["norm"] and "zero-centered" in report["norm"]
    assert "shared expert is added ungated" in report["mlp.shared_expert_gate"]
    assert report["padded_vocab"].startswith("vocab_size")

    none_declared = copy.deepcopy(F.real_hf())
    none_declared.pop("num_nextn_predict_layers")
    cfg0, report0 = import_hf_report(none_declared)
    assert cfg0.declared_mtp_depth == 0
    assert report0["num_nextn_predict_layers"] != report["num_nextn_predict_layers"]


def test_no_vocabulary_padding_is_applied_and_the_record_says_why():
    """``padded_vocab == vocab``, read off the incumbent rather than invented.

    A padded row enters the softmax normalizer of every logprob, so the granule is a numerics
    decision about the family. The released vocabulary is already a multiple of the fleet's 128, so
    for this checkpoint the two agree; the assertion is that this importer states what the incumbent
    states and does not quietly start rounding.
    """
    cfg, incumbent_cfg = F.configs(F.real_hf())
    assert cfg.vocab == cfg.padded_vocab == incumbent_cfg.padded_vocab == 154880
    assert 154880 % 128 == 0
    odd = {**copy.deepcopy(F.real_hf()), "vocab_size": 154881}
    mine, theirs = import_hf(odd), F.configs(odd)[1]
    assert mine.padded_vocab == theirs.padded_vocab == 154881


@pytest.mark.parametrize(
    "key,value",
    [
        ("n_group", 2),
        ("topk_group", 2),
        ("attention_bias", True),
        ("num_key_value_heads", 1),
        ("topk_method", "greedy"),
        ("norm_topk_prob", False),
        ("hidden_act", "gelu"),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("partial_rotary_factor", 0.5),
        ("tie_word_embeddings", True),
        ("num_nextn_predict_layers", 2),
        ("model_type", "glm4_moe"),
        ("architectures", ["Glm4MoeForCausalLM"]),
        ("unknown_architecture_key", 7),
    ],
)
def test_unsupported_numerics_refuse(key, value):
    raw = copy.deepcopy(F.real_hf())
    raw[key] = value
    with pytest.raises(DialectError):
        import_hf(raw)


@pytest.mark.parametrize(
    "key",
    [
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
        "intermediate_size",
        "moe_intermediate_size",
        "n_routed_experts",
        "num_experts_per_tok",
        "n_shared_experts",
        "routed_scaling_factor",
        "first_k_dense_replace",
        "vocab_size",
        "rms_norm_eps",
        "rope_theta",
    ],
)
def test_a_missing_required_key_refuses_rather_than_defaulting(key):
    raw = copy.deepcopy(F.real_hf())
    raw.pop(key)
    with pytest.raises(DialectError, match="is absent"):
        import_hf(raw)


def test_the_config_refuses_a_geometry_its_own_components_could_not_build():
    raw = copy.deepcopy(F.real_hf())
    raw["first_k_dense_replace"] = 48  # one past the 47 decoder rows
    with pytest.raises(DialectError, match="outside the 47 decoder rows"):
        import_hf(raw)
    raw = copy.deepcopy(F.real_hf())
    raw["num_experts_per_tok"] = 65  # more experts than the row has
    with pytest.raises(DialectError, match="selects outside"):
        import_hf(raw)


def test_a_grouped_query_head_count_refuses_because_mla_shares_one_latent_stream():
    """``num_key_value_heads`` != ``num_attention_heads`` is a GQA row, not this architecture."""
    raw = copy.deepcopy(F.real_hf())
    raw["num_key_value_heads"] = 4
    with pytest.raises(DialectError, match="shares one latent kv stream"):
        import_hf(raw)


def test_import_does_not_mutate_the_checkpoint_config():
    raw = copy.deepcopy(F.real_hf())
    before = copy.deepcopy(raw)
    import_hf(raw)
    assert raw == before


def test_config_from_hf_is_the_resolution_entry_point_and_the_folder_is_unregistered():
    """``config_from_hf`` is the name ``models/__init__.py`` would call -- and does not, on purpose.

    This folder is the component-tier port of a checkpoint that already has a production entry, so
    ``SUPPORTED`` names only the incumbent and nothing dispatches a real run here yet.
    """
    from isoexec.models import SUPPORTED

    assert config_from_hf is import_hf
    assert "glm4_7_flash" in SUPPORTED and "glm4_7_flash_experimental" not in SUPPORTED


def test_the_tiny_fixture_is_the_incumbent_suite_s_own_dict():
    """Guard the fixture: the parity oracle and this port must be reading ONE tiny checkpoint."""
    from isoexec.models.tests.test_glm4_7_flash_cpu import HF

    assert F.tiny_hf() == dict(HF)
    cfg = import_hf(F.tiny_hf())
    assert (cfg.num_layers, cfg.first_k_dense, cfg.num_experts, cfg.top_k) == (2, 1, 4, 2)
    assert cfg.rope_style == "interleaved" and cfg.routed_scale == 1.8
