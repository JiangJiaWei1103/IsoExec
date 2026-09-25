"""The importer: what it reads, what it refuses, and what it records about the MTP head it drops.

The config is the model's INPUT, so the cases here are about the boundary between a checkpoint this
folder has READ and one it is guessing at. An unknown architecture-relevant key refuses, a value
outside the pinned set refuses, and the HF dict is never mutated.
"""

from __future__ import annotations

import copy

import pytest

from isoexec.models.dialect import DialectError
from isoexec.models.mimo_7b_experimental import MiMoConfig, config_from_hf, import_hf, import_hf_report

from . import _fixtures as F


def test_the_real_checkpoint_imports_to_the_geometry_the_incumbent_reads():
    """Field for field against the incumbent's ``ModelConfig``, so the two cannot drift apart."""
    cfg, incumbent_cfg = F.configs(F.real_hf())
    assert isinstance(cfg, MiMoConfig)
    spec, mlp = incumbent_cfg.layers[0]
    assert cfg.hidden == incumbent_cfg.hidden
    assert (cfg.vocab, cfg.padded_vocab) == (incumbent_cfg.vocab, incumbent_cfg.padded_vocab)
    assert (cfg.rms_eps, cfg.tied_head) == (incumbent_cfg.rms_eps, incumbent_cfg.tied_head)
    assert cfg.num_layers == len(incumbent_cfg.layers)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (spec.num_q_heads, spec.num_kv_heads, spec.head_dim)
    assert (cfg.rope_theta, cfg.qkv_bias) == (spec.rope_theta, spec.qkv_bias)
    assert cfg.intermediate == mlp.intermediate_size
    # The row facts this architecture does NOT have, asserted on the incumbent side too.
    assert (spec.qk_norm, spec.out_gate, spec.mrope_section) == (None, None, None)
    assert (spec.partial_rotary, spec.rope_style) == (1.0, "neox")
    assert not mlp.is_moe
    # And the norm convention, which is the one thing that makes MiMo not a Qwen.
    assert incumbent_cfg.norm == "rms"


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
    assert report["padded_vocab"].startswith("round_up(vocab_size, 128)")

    none_declared = dict(F.real_hf())
    none_declared.pop("num_nextn_predict_layers")
    cfg0, report0 = import_hf_report(none_declared)
    assert cfg0.declared_mtp_depth == 0
    assert report0["num_nextn_predict_layers"] != report["num_nextn_predict_layers"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("use_sliding_window", True),
        ("use_mrope", True),
        ("hidden_act", "gelu"),
        ("attention_bias", False),
        ("tie_word_embeddings", True),
        ("model_type", "qwen3_5"),
        ("architectures", ["Qwen2ForCausalLM"]),
        ("num_nextn_predict_layers", 2),
        ("rope_scaling", {"rope_type": "yarn", "factor": 4.0}),
        ("partial_rotary_factor", 0.25),
        ("unknown_math", 1),
    ],
)
def test_unsupported_numerics_refuse(key, value):
    raw = copy.deepcopy(F.real_hf())
    raw[key] = value
    with pytest.raises(DialectError):
        import_hf(raw)


@pytest.mark.parametrize("key", ["hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "rms_norm_eps"])
def test_a_missing_required_key_refuses_rather_than_defaulting(key):
    raw = copy.deepcopy(F.real_hf())
    raw.pop(key)
    with pytest.raises(DialectError, match="is absent"):
        import_hf(raw)


def test_import_does_not_mutate_the_checkpoint_config():
    raw = copy.deepcopy(F.real_hf())
    before = copy.deepcopy(raw)
    import_hf(raw)
    assert raw == before


def test_config_from_hf_is_the_resolution_entry_point_and_the_folder_is_unregistered():
    """``config_from_hf`` is the name ``models/__init__.py`` would call -- and does not, on purpose.

    This folder is a second implementation of a checkpoint that already has a production entry.
    Dispatching a real run here is not what it is for, so ``SUPPORTED`` names only the incumbent.
    """
    from isoexec.models import SUPPORTED

    assert config_from_hf is import_hf
    assert "mimo_7b" in SUPPORTED and "mimo_7b_experimental" not in SUPPORTED


def test_the_config_refuses_a_geometry_its_own_components_could_not_build():
    raw = copy.deepcopy(F.real_hf())
    raw["num_key_value_heads"] = 7  # 32 query heads is not a whole multiple of 7
    with pytest.raises(DialectError, match="whole multiple"):
        import_hf(raw)
