"""The importer this folder does NOT author, exercised on the checkpoint it does.

``config_from_hf`` IS the family importer -- that is this folder's Tier-0 decision, asserted as
identity rather than described, because "shared" is only worth anything if it is the same object.

What is left to prove here is about THIS checkpoint: that the committed ``config.json`` imports to
the geometry the incumbent reads from the same bytes, that the 27B and the 9B differ in exactly one
field, and that the gate key -- the one field that differs -- is READ and never inferred in either
direction.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from isoexec.models.dialect import DialectError, UnknownHFKeyError
from isoexec.models.qwen3_5_35b_a3b.component_config import Qwen35Config
from isoexec.models.qwen3_6_27b.component_config import config
from isoexec.models.qwen3_6_27b.component_config import config_from_hf
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf_report
from isoexec.models.qwen3_6_27b.component_config import HF_27B, MODEL_ID, OUT_GATE

from . import _fixtures as F


def test_this_folder_shares_the_family_importer_rather_than_agreeing_with_it():
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf as family_import

    assert import_hf is family_import
    assert config_from_hf(HF_27B) == import_hf(HF_27B) == config()
    assert isinstance(config(), Qwen35Config)
    assert MODEL_ID == "qwen3_6_27b"


def test_the_named_gate_constant_is_a_signpost_and_not_a_second_source_of_truth():
    """``OUT_GATE`` is findable prose; the VALUE comes out of the checkpoint through the importer.

    A constant that the config did not have to agree with would be the second place this fact
    lives, and the whole reason the 27B reads ``output_gate_type`` at all is that a second place is
    where a wrong gate comes from.
    """
    assert OUT_GATE == HF_27B["text_config"]["output_gate_type"] == config().out_gate == "swish"


def test_the_committed_checkpoint_imports_to_the_geometry_the_incumbent_reads():
    """Field for field against the incumbent's ``ModelConfig``, so the two cannot drift apart."""
    cfg, incumbent_cfg = F.configs(F.real_hf())
    gdn_spec, mlp = incumbent_cfg.layers[0]
    attn_spec, _ = incumbent_cfg.layers[3]
    assert cfg.model_id == incumbent_cfg.model_id == "qwen3_5/64x5120"
    assert cfg.hidden == incumbent_cfg.hidden
    assert (cfg.vocab, cfg.padded_vocab) == (incumbent_cfg.vocab, incumbent_cfg.padded_vocab)
    assert (cfg.rms_eps, cfg.tied_head) == (incumbent_cfg.rms_eps, incumbent_cfg.tied_head)
    assert cfg.num_layers + cfg.mtp_depth == len(incumbent_cfg.layers)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (
        attn_spec.num_q_heads,
        attn_spec.num_kv_heads,
        attn_spec.head_dim,
    )
    # THE delta, read on both sides from the same bytes.
    assert cfg.out_gate == attn_spec.out_gate == "swish"
    assert (cfg.rope_theta, cfg.partial_rotary) == (attn_spec.rope_theta, attn_spec.partial_rotary)
    assert (cfg.mrope_section, cfg.mrope_interleaved) == (attn_spec.mrope_section, attn_spec.mrope_interleaved)
    assert (cfg.key_heads, cfg.value_heads) == (gdn_spec.num_key_heads, gdn_spec.num_value_heads)
    assert not cfg.is_moe and not mlp.is_moe
    assert cfg.intermediate == mlp.intermediate_size == 17408
    assert incumbent_cfg.norm == "rms_zero_centered"


def test_the_27b_and_the_9b_differ_in_exactly_the_fields_a_reader_would_name():
    """The derivative relationship, made checkable.

    The incumbent folder describes the 27B as a ``dataclasses.replace`` over the 9B's config; this
    asserts the same thing over the two REAL configs, both produced by the same importer from their
    own ``config.json``. Seven fields differ: the derived id, four widths and counts, the row list
    (the same 3:1 pattern over twice as many rows) -- and the gate, which is the only one of the
    seven that is not a shape, and therefore the only one that changes what a correct model RUNS.
    """
    from isoexec.models.qwen3_5_9b.component_config import config as nine_b_config

    small, big = nine_b_config(), config()
    delta = {
        field.name
        for field in dataclasses.fields(big)
        if getattr(big, field.name) != getattr(small, field.name)
    }
    assert delta == {
        "model_id",
        "hidden",
        "intermediate",
        "heads",
        "value_heads",
        "layer_types",  # 64 rows against 32 -- the same 3:1 pattern, repeated longer
        "out_gate",
    }
    assert (small.out_gate, big.out_gate) == ("sigmoid", "swish")
    assert small.layer_types[:4] == big.layer_types[:4]


def test_the_report_records_what_it_assumed_and_what_it_ignored():
    cfg, report = import_hf_report(F.real_hf())
    assert cfg.num_layers == 64
    assert report["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert report["padded_vocab"].startswith("round_up(vocab_size, 128)")
    assert "mcore clone-of-last" in report["mtp.row"]
    assert "ignored: capacity fact" in report["text_config.max_position_embeddings"]
    # The gate is STATED by this checkpoint, so it is NOT in the provenance -- the record names
    # what the importer FILLED IN, and here it filled nothing. The 9B, whose config omits the key,
    # records ``output_gate_type: "sigmoid"`` as an assumed default in exactly this slot. That
    # contrast is the record doing its job: "read from the file" and "supplied by the importer"
    # are different facts about a deployment and a reader must be able to tell them apart.
    from isoexec.models.qwen3_5_9b.component_config import config as nine_b_config
    from isoexec.models.qwen3_5_9b.component_config import HF_9B

    assert "output_gate_type" not in report
    assert "text_config.output_gate_type" not in report
    _, nine_b_report = import_hf_report(HF_9B)
    assert nine_b_report["text_config.output_gate_type"] == "sigmoid" == nine_b_config().out_gate


def test_the_output_gate_function_is_read_and_never_inferred():
    """Dropping the key must NOT leave the 27B at swish, and must not be silently wrong either.

    The importer's pinned default is sigmoid, which is the RIGHT default for the family and the
    WRONG value for this checkpoint -- so a 27B config that lost the key imports to a different
    model. That is the failure this case pins: the value has to come from the file.
    """
    without = copy.deepcopy(HF_27B)
    del without["text_config"]["output_gate_type"]
    assert import_hf(without).out_gate == "sigmoid" != config().out_gate
    gelu = copy.deepcopy(HF_27B)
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
    raw = copy.deepcopy(HF_27B)
    raw["text_config"][key] = value
    with pytest.raises(DialectError):
        import_hf(raw)


@pytest.mark.parametrize(
    "key", ["hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "rms_norm_eps"]
)
def test_a_missing_required_key_refuses_rather_than_defaulting(key):
    raw = copy.deepcopy(HF_27B)
    raw["text_config"].pop(key)
    with pytest.raises(DialectError, match="is absent"):
        import_hf(raw)


def test_an_unknown_architecture_relevant_key_refuses_by_name():
    raw = copy.deepcopy(HF_27B)
    raw["text_config"]["rotary_interleaved_v2"] = True
    with pytest.raises(UnknownHFKeyError, match="rotary_interleaved_v2"):
        import_hf(raw)


def test_import_does_not_mutate_the_committed_checkpoint_config():
    before = copy.deepcopy(HF_27B)
    import_hf(HF_27B)
    import_hf(HF_27B)
    assert HF_27B == before


def test_checkpoint_routes_to_the_canonical_component_folder():
    from isoexec.models import component_folder_for, build_component_model

    raw = F.real_hf()
    folder = component_folder_for(raw)
    assert folder == "isoexec.models.qwen3_6_27b"
    model = build_component_model(folder, raw)
    assert all(parameter.is_meta for parameter in model.parameters())
