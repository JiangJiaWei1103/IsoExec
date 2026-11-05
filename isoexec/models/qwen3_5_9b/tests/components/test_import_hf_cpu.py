"""Strict Qwen3.5-9B checkpoint import tests covering geometry, rejected architecture fields and
provenance. The shared family importer selects dense MLPs and a sigmoid output gate.
"""

from __future__ import annotations

import copy

import pytest

from isoexec.models.dialect import DialectError, UnknownHFKeyError
from isoexec.schema import Attn, GDN
from isoexec.models.qwen3_5_35b_a3b.component_config import Qwen35Config
from isoexec.models.qwen3_5_9b.component_config import config
from isoexec.models.qwen3_5_9b.component_config import config_from_hf
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf_report
from isoexec.models.qwen3_5_9b.component_config import HF_9B, MODEL_ID

from isoexec.models.qwen3_5_9b.tests.components import _fixtures as F


def test_this_folder_shares_the_family_importer_rather_than_agreeing_with_it():
    """Require the checkpoint entry point to reuse the family importer by identity."""
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf as family_import

    assert import_hf is family_import
    assert config_from_hf(HF_9B) == import_hf(HF_9B) == config()
    assert isinstance(config(), Qwen35Config)
    assert MODEL_ID == "qwen3_5_9b"


def test_the_committed_checkpoint_imports_to_the_geometry_the_incumbent_reads():
    """Field for field against the incumbent's ``ModelConfig``, so the two cannot drift apart."""
    cfg, incumbent_cfg = F.configs(F.real_hf())
    gdn_spec, mlp = incumbent_cfg.layers[0]
    attn_spec, _ = incumbent_cfg.layers[3]
    assert isinstance(gdn_spec, GDN) and isinstance(attn_spec, Attn)
    assert cfg.model_id == incumbent_cfg.model_id == "qwen3_5/32x4096"
    assert cfg.hidden == incumbent_cfg.hidden
    assert (cfg.vocab, cfg.padded_vocab) == (incumbent_cfg.vocab, incumbent_cfg.padded_vocab)
    assert (cfg.rms_eps, cfg.tied_head) == (incumbent_cfg.rms_eps, incumbent_cfg.tied_head)
    # The MTP rows are appended to the incumbent's one layer table; this config counts them apart.
    assert cfg.num_layers + cfg.mtp_depth == len(incumbent_cfg.layers)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (
        attn_spec.num_q_heads,
        attn_spec.num_kv_heads,
        attn_spec.head_dim,
    )
    assert (cfg.rope_theta, cfg.partial_rotary, cfg.out_gate) == (
        attn_spec.rope_theta,
        attn_spec.partial_rotary,
        attn_spec.out_gate,
    )
    assert (cfg.mrope_section, cfg.mrope_interleaved) == (attn_spec.mrope_section, attn_spec.mrope_interleaved)
    assert (cfg.key_heads, cfg.value_heads) == (gdn_spec.num_key_heads, gdn_spec.num_value_heads)
    assert (cfg.key_head_dim, cfg.value_head_dim, cfg.conv_kernel) == (
        gdn_spec.key_head_dim,
        gdn_spec.value_head_dim,
        gdn_spec.conv_kernel,
    )
    # And the MLP, which is the whole delta from the base member -- on both sides.
    assert not cfg.is_moe and not mlp.is_moe
    assert cfg.intermediate == mlp.intermediate_size == 12288
    assert incumbent_cfg.norm == "rms_zero_centered"


def test_the_dense_arm_is_reached_because_the_checkpoint_says_dense():
    """Require model_type to select the dense arm and exclude mixture-only fields."""
    cfg, report = import_hf_report(F.real_hf())
    assert cfg.model_id.startswith("qwen3_5/")
    assert report["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    padded, mtp = report["padded_vocab"], report["mtp.row"]
    assert isinstance(padded, str) and isinstance(mtp, str)
    assert padded.startswith("round_up(vocab_size, 128)")
    assert "mcore clone-of-last" in mtp
    assert report["text_config.output_gate_type"] == "silu"

    claims_mixture = copy.deepcopy(HF_9B)
    claims_mixture["model_type"] = claims_mixture["text_config"]["model_type"] = "qwen3_5_moe"
    # The first mixture key the MoE arm reads, absent from a dense file, and named in the refusal.
    with pytest.raises(DialectError, match=r"'text_config\.moe_intermediate_size' is absent"):
        import_hf(claims_mixture)


def test_the_output_gate_function_is_read_and_never_inferred():
    """Read the explicit gate function and record an importer default only when the key is absent."""
    assert "output_gate_type" not in HF_9B["text_config"]
    assert import_hf(HF_9B).out_gate == "sigmoid"
    swish = copy.deepcopy(HF_9B)
    swish["text_config"]["output_gate_type"] = "swish"
    assert (import_hf(swish).out_gate, import_hf(swish).gdn_out_gate) == ("sigmoid", "silu")
    gelu = copy.deepcopy(HF_9B)
    gelu["text_config"]["output_gate_type"] = "gelu"
    with pytest.raises(DialectError, match="not representable"):
        import_hf(gelu)


@pytest.mark.parametrize(
    "key,value",
    [
        ("attention_bias", True),
        ("hidden_act", "gelu"),
        ("attn_output_gate", False),
        ("mlp_only_layers", [0]),
        ("mamba_ssm_dtype", "bfloat16"),
        ("mtp_use_dedicated_embeddings", True),
        ("unknown_math", 1),
    ],
)
def test_unsupported_numerics_refuse(key, value):
    raw = copy.deepcopy(HF_9B)
    raw["text_config"][key] = value
    with pytest.raises(DialectError):
        import_hf(raw)


@pytest.mark.parametrize(
    "key", ["hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "rms_norm_eps"]
)
def test_a_missing_required_key_refuses_rather_than_defaulting(key):
    raw = copy.deepcopy(HF_9B)
    raw["text_config"].pop(key)
    with pytest.raises(DialectError, match="is absent"):
        import_hf(raw)


def test_an_unknown_architecture_relevant_key_refuses_by_name():
    raw = copy.deepcopy(HF_9B)
    raw["text_config"]["rotary_interleaved_v2"] = True
    with pytest.raises(UnknownHFKeyError, match="rotary_interleaved_v2"):
        import_hf(raw)


def test_import_does_not_mutate_the_committed_checkpoint_config():
    """The literal in ``config.py`` is read by every proof in this folder; an importer that wrote
    into it would make the second case in a session a different model from the first."""
    before = copy.deepcopy(HF_9B)
    import_hf(HF_9B)
    import_hf(HF_9B)
    assert HF_9B == before


def test_the_padded_vocabulary_is_tp_independent():
    """A padded row enters the softmax normalizer of every logprob, so the granule is a constant
    and never ``make_vocab_size_divisible_by * TP``."""
    assert import_hf(HF_9B).padded_vocab == 248320  # already a multiple of 128: no padding
    raw = copy.deepcopy(HF_9B)
    raw["text_config"]["vocab_size"] = 2049
    cfg = import_hf(raw)
    assert (cfg.vocab, cfg.padded_vocab) == (2049, 2176)


def test_checkpoint_routes_to_the_canonical_component_folder():
    from isoexec.models.v1.registry import component_folder_for, build_component_model

    raw = F.real_hf()
    folder = component_folder_for(raw)
    assert folder == "isoexec.models.qwen3_5_9b"
    model = build_component_model(folder, raw)
    assert all(parameter.is_meta for parameter in model.parameters())
