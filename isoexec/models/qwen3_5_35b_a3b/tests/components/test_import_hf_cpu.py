"""The importer's refusals: a one-way import never guesses.

Every architecture-relevant key is read explicitly with a pinned default, and a key the importer
does not know refuses by name rather than being ignored. The cases below are the ones where a
silent default would produce a model that runs and is wrong.
"""

from __future__ import annotations

import copy

import pytest

from isoexec.models.dialect import DialectError, UnknownHFKeyError
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf_report

from . import _fixtures as F


def test_the_real_import_records_what_it_assumed_and_what_it_ignored():
    cfg, assumed = import_hf_report(F.real_hf())
    assert cfg.num_layers == 40
    # The provenance is import history, not model definition, so it is returned and not carried.
    assert assumed["vision_config"].startswith("ignored: vision tower")
    assert "ignored: capacity fact" in assumed["text_config.max_position_embeddings"]
    assert assumed["text_config.output_gate_type"] == "sigmoid"
    assert "mcore clone-of-last" in assumed["mtp.row"]
    assert not hasattr(cfg, "assumed_defaults")


def test_an_unknown_architecture_relevant_key_refuses_by_name():
    hf = copy.deepcopy(F.tiny_hf())
    hf["text_config"]["rotary_interleaved_v2"] = True
    with pytest.raises(UnknownHFKeyError, match="rotary_interleaved_v2"):
        import_hf(hf)


def test_the_dense_hybrid_is_the_same_importer_and_the_mlp_kind_is_read_not_guessed():
    """The dense members of this family are an ARM of this importer, not a second folder.

    The discriminator is the checkpoint's own ``model_type``: flipping it to the dense spelling and
    handing the dense MLP field yields a dense config off the same file, and the mixture fields go
    to zero rather than being carried at a value nothing reads. A checkpoint whose two halves
    disagree about which it is refuses, because one of the two is not this checkpoint's.
    """
    hf = copy.deepcopy(F.tiny_hf())
    hf["model_type"] = hf["text_config"]["model_type"] = "qwen3_5"
    for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
        hf["text_config"].pop(key)
    hf["text_config"]["intermediate_size"] = 512
    cfg = import_hf(hf)
    assert not cfg.is_moe
    assert (cfg.intermediate, cfg.num_experts, cfg.top_k, cfg.shared_intermediate) == (512, 0, 0, 0)
    # ... and the hybrid, the gate and the MTP row are untouched: only the MLP differs.
    assert cfg.layer_types == ("linear_attention",) * 3 + ("full_attention",)
    assert (cfg.out_gate, cfg.mtp_depth) == ("sigmoid", 1)

    mismatched = copy.deepcopy(hf)
    mismatched["text_config"]["model_type"] = "qwen3_5_moe_text"
    with pytest.raises(DialectError, match="does not match model_type"):
        import_hf(mismatched)


def test_a_model_type_outside_the_family_refuses_by_name():
    hf = copy.deepcopy(F.tiny_hf())
    hf["model_type"] = hf["text_config"]["model_type"] = "qwen3_next"
    with pytest.raises(DialectError, match="is not this family's architecture"):
        import_hf(hf)


def test_a_mixture_key_in_a_dense_checkpoint_refuses_instead_of_being_pinned_and_ignored():
    """``decoder_sparse_step`` is a router fact. A dense config that spelled one has not been read.

    The mixture pins are taken only on the mixture arm, so on the dense arm the key reaches
    ``finish()`` as the unknown architecture-relevant key it is.
    """
    hf = copy.deepcopy(F.tiny_hf())
    hf["model_type"] = hf["text_config"]["model_type"] = "qwen3_5"
    for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
        hf["text_config"].pop(key)
    hf["text_config"]["intermediate_size"] = 512
    hf["text_config"]["decoder_sparse_step"] = 1
    with pytest.raises(UnknownHFKeyError, match="decoder_sparse_step"):
        import_hf(hf)


def test_the_output_gate_function_is_read_and_never_inferred():
    """Qwen3.5 gates with sigmoid and Qwen3.6 declares swish; inferring one would be wrong bits."""
    hf = copy.deepcopy(F.tiny_hf())
    hf["text_config"]["output_gate_type"] = "swish"
    assert import_hf(hf).out_gate == "swish"
    hf["text_config"]["output_gate_type"] = "gelu"
    with pytest.raises(DialectError, match="not representable"):
        import_hf(hf)


def test_the_hybrid_pattern_is_never_assumed():
    """Which rows are linear is the architecture. A config that states neither ``layer_types`` nor
    ``full_attention_interval`` refuses instead of defaulting to a pattern."""
    hf = copy.deepcopy(F.tiny_hf())
    del hf["text_config"]["full_attention_interval"]
    with pytest.raises(DialectError, match="neither layer_types nor full_attention_interval"):
        import_hf(hf)


def test_layer_types_and_the_interval_must_agree():
    hf = copy.deepcopy(F.tiny_hf())
    hf["text_config"]["layer_types"] = ["full_attention"] * 4
    with pytest.raises(DialectError, match="disagrees with full_attention_interval"):
        import_hf(hf)


def test_the_padded_vocabulary_is_tp_independent():
    """A padded row enters the softmax normalizer of every logprob, so the granule is a constant
    and never ``make_vocab_size_divisible_by * TP``."""
    hf = copy.deepcopy(F.tiny_hf())
    hf["text_config"]["vocab_size"] = 2049
    cfg = import_hf(hf)
    assert (cfg.vocab, cfg.padded_vocab) == (2049, 2176)  # round_up(2049, 128)
    assert import_hf(F.real_hf()).padded_vocab == 248320  # already a multiple of 128: no padding
