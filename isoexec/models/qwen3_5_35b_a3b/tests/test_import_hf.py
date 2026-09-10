"""L0: the HF importer on the committed 35B-A3B and 9B config fixtures (and the live HF cache when
present), the tiny variants, the import report, and unknown-key / unsupported-value refusal."""

import copy
import glob
import json
import os

import pytest

from isoexec.models.dialect import (
    DialectError,
    UnknownHFKeyError,
)
from isoexec.models.qwen3_5_35b_a3b import (
    CPR_CHUNK_SIZE,
    TINY_DENSE_HF,
    TINY_MOE_HF,
    import_hf,
    import_hf_report,
    precision_for,
    tiny_configs,
)
from isoexec.models.qwen3_5_35b_a3b.profile import (
    ADMITTED_FULL_ATTENTION_INTERVALS,
    check_structural_constraints,
    full_attention_interval,
)
from isoexec.schema import (
    GDN,
    Attn,
    Mlp,
    Mtp,
    decoder_rows,
    mtp_rows,
    validate_config,
)

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
HF_CACHE_GLOB = "/mnt/local_store/hf/hub/models--Qwen--Qwen3.5-35B-A3B-Base/snapshots/*/config.json"


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def cfg35():
    return import_hf(load("qwen3_5_35b_a3b_config.json"))


@pytest.fixture(scope="module")
def cfg9():
    return import_hf(load("qwen3_5_9b_config.json"))


def test_live_hf_cache_config_equals_fixture():
    paths = glob.glob(HF_CACHE_GLOB)
    if not paths:
        pytest.skip("35B HF cache not present")
    with open(paths[0], encoding="utf-8") as f:
        live = json.load(f)
    assert live == load("qwen3_5_35b_a3b_config.json")
    assert import_hf(live) == import_hf(load("qwen3_5_35b_a3b_config.json"))


def test_35b_structure(cfg35):
    validate_config(cfg35)
    assert cfg35.model_id == "qwen3_5_moe/40x2048"
    dec = decoder_rows(cfg35)
    assert len(dec) == 40 and len(cfg35.layers) == 41
    attn_idx = [i for i, (m, _) in enumerate(dec) if isinstance(m, Attn)]
    gdn_idx = [i for i, (m, _) in enumerate(dec) if isinstance(m, GDN)]
    assert attn_idx == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] and len(gdn_idx) == 30
    a = dec[3][0]
    assert a == Attn(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        rope_theta=1e7,
        partial_rotary=0.25,
        rope_style="neox",
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
        qk_norm="rms_zero_centered",
        out_gate="sigmoid",
    )
    assert a.rotary_dim == 64 and sum(a.mrope_section) == a.rotary_dim // 2
    assert dec[0][0] == GDN(
        num_key_heads=16,
        num_value_heads=32,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel=4,
        chunk_size=64,
        out_norm="gated_rms_zero_centered",
    )
    m = dec[0][1]
    assert m == Mlp(
        intermediate_size=512,
        num_experts=256,
        top_k=8,
        shared_intermediate=512,
        routing="softmax_renorm",
        activation="silu_mul",
    )
    assert m.is_moe and all(mlp == m for _, mlp in cfg35.layers)
    assert cfg35.mtp == Mtp(depth=1, proj="fused_eh", share_weights=False)
    assert mtp_rows(cfg35) == (dec[39],)
    assert (cfg35.norm, cfg35.rms_eps) == ("rms_zero_centered", 1e-6)
    # 248320 = 1940 * 128: no padding
    assert (cfg35.vocab, cfg35.padded_vocab, cfg35.hidden, cfg35.tied_head) == (248320, 248320, 2048, False)
    assert cfg35.padded_vocab % 128 == 0 and cfg35.padded_vocab % 8 == 0
    assert check_structural_constraints(cfg35) == []


def test_35b_import_report():
    _, ad = import_hf_report(load("qwen3_5_35b_a3b_config.json"))
    assert ad["text_config.norm_topk_prob"] is True
    assert ad["text_config.decoder_sparse_step"] == 1
    assert ad["vision_config"].startswith("ignored:")
    assert ad["text_config.max_position_embeddings"].startswith("ignored:")
    assert ad["text_config.router_aux_loss_coef"].startswith("ignored:")
    assert ad["linear_attn.chunk_size"] == CPR_CHUNK_SIZE
    assert ad["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    assert "text_config.layer_types" not in ad  # given explicitly in the file
    # keys present in the file are NOT recorded as assumed
    assert "text_config.attn_output_gate" not in ad and "text_config.mamba_ssm_dtype" not in ad


def test_9b_dense(cfg9):
    validate_config(cfg9)
    assert cfg9.model_id == "qwen3_5/32x4096"
    dec = decoder_rows(cfg9)
    assert len(dec) == 32 and len(cfg9.layers) == 33
    assert sum(isinstance(m, Attn) for m, _ in dec) == 8
    assert (dec[3][0].num_q_heads, dec[3][0].num_kv_heads, dec[3][0].head_dim) == (16, 4, 256)
    assert dec[0][1] == Mlp(intermediate_size=12288, activation="silu_mul")
    assert not dec[0][1].is_moe
    assert mtp_rows(cfg9) == (dec[31],)
    assert cfg9.hidden == 4096 and cfg9.padded_vocab == 248320
    assert check_structural_constraints(cfg9) == []


def test_chunk_size_matches_legacy_profile():
    # 64 was the bridge-era ``ModelProfile.gdn_chunk_size`` default; that record is deleted, so the
    # constant is pinned here directly against vLLM's FLA_CHUNK_SIZE, which is what it must equal.
    assert CPR_CHUNK_SIZE == 64


def test_tiny_configs():
    tiny = tiny_configs()
    assert set(tiny) == {"tiny_moe", "tiny_dense"}
    moe, dense = tiny["tiny_moe"], tiny["tiny_dense"]
    for cfg in (moe, dense):
        validate_config(cfg)
        assert check_structural_constraints(cfg) == []
        dec = decoder_rows(cfg)
        assert [type(m).__name__ for m, _ in dec] == ["GDN"] * 3 + ["Attn"]
        assert (dec[3][0].num_q_heads, dec[3][0].num_kv_heads, dec[3][0].head_dim) == (4, 2, 64)
        assert dec[0][0] == GDN(
            num_key_heads=4,
            num_value_heads=8,
            key_head_dim=32,
            value_head_dim=32,
            conv_kernel=4,
            chunk_size=64,
            out_norm="gated_rms_zero_centered",
        )
        assert cfg.hidden == 256 and cfg.vocab == 2048 and cfg.padded_vocab == 2048
        assert dec[3][0].mrope_section == (3, 3, 2) and dec[3][0].mrope_interleaved
        assert len(cfg.layers) == 5 and mtp_rows(cfg) == (dec[3],)
    assert decoder_rows(moe)[0][1] == Mlp(intermediate_size=128, num_experts=8, top_k=2, shared_intermediate=128)
    assert decoder_rows(dense)[0][1] == Mlp(intermediate_size=512)
    assert moe.model_id == "qwen3_5_moe/4x256" and dense.model_id == "qwen3_5/4x256"


def test_precision_for(cfg35):
    p = precision_for(cfg35, "bf16_triton")
    assert "*" not in p and p["logprobs.head"].boundary_out_dtype == "fp32"
    assert p["mm"].gemm_impl == "triton_batch_invariant" and p["gdn.core"].boundary_out_dtype == "bf16"
    assert precision_for(cfg35, "bf16_cublaslt")["mm"].gemm_impl == "cublaslt_pinned"
    with pytest.raises(KeyError):
        precision_for(cfg35, "fp8")


def test_import_does_not_mutate_input():
    raw = load("qwen3_5_35b_a3b_config.json")
    snapshot = copy.deepcopy(raw)
    import_hf(raw)
    assert raw == snapshot


# --- refusals ---------------------------------------------------------------------------------------


def _mut(base, **text_over):
    d = copy.deepcopy(base)
    d["text_config"].update(text_over)
    return d


def test_unknown_key_refuses_with_name():
    with pytest.raises(UnknownHFKeyError, match="text_config.sliding_window") as ei:
        import_hf(_mut(TINY_MOE_HF, sliding_window=4096))
    assert ei.value.keys == ["text_config.sliding_window"]
    d = copy.deepcopy(TINY_MOE_HF)
    d["mystery_root_key"] = 1
    with pytest.raises(UnknownHFKeyError, match="mystery_root_key"):
        import_hf(d)
    # allowlisted keys never refuse
    d = copy.deepcopy(TINY_MOE_HF)
    d["bos_token_id"] = 1
    d["text_config"]["dtype"] = "bfloat16"
    d["text_config"]["use_cache"] = True
    import_hf(d)


def test_unsupported_values_refuse():
    with pytest.raises(DialectError, match="attn_output_gate"):
        import_hf(_mut(TINY_MOE_HF, attn_output_gate=False))
    with pytest.raises(DialectError, match="norm_topk_prob"):
        import_hf(_mut(TINY_MOE_HF, norm_topk_prob=False))
    with pytest.raises(DialectError, match="mlp_only_layers"):
        import_hf(_mut(TINY_MOE_HF, mlp_only_layers=[1]))
    with pytest.raises(DialectError, match="hidden_act"):
        import_hf(_mut(TINY_MOE_HF, hidden_act="gelu"))
    with pytest.raises(DialectError, match="mamba_ssm_dtype"):
        import_hf(_mut(TINY_MOE_HF, mamba_ssm_dtype="bfloat16"))
    with pytest.raises(DialectError, match="mtp_use_dedicated_embeddings"):
        import_hf(_mut(TINY_MOE_HF, mtp_use_dedicated_embeddings=True))
    with pytest.raises(DialectError, match="layer_types"):
        import_hf(_mut(TINY_MOE_HF, layer_types=["full_attention"] * 4))  # disagrees with interval
    with pytest.raises(DialectError, match="rope"):
        import_hf(
            _mut(
                TINY_MOE_HF,
                rope_parameters={
                    "rope_type": "yarn",
                    "rope_theta": 1e7,
                    "factor": 4.0,
                    "original_max_position_embeddings": 4096,
                },
            )
        )
    with pytest.raises(DialectError, match="rope_theta"):
        import_hf(_mut(TINY_MOE_HF, rope_theta=5e6))  # disagrees with rope_parameters.rope_theta
    with pytest.raises(DialectError, match="mrope_section"):
        rp = dict(TINY_MOE_HF["text_config"]["rope_parameters"], mrope_section=[4, 4, 4])
        import_hf(_mut(TINY_MOE_HF, rope_parameters=rp))
    with pytest.raises(DialectError, match="required HF config key"):
        d = copy.deepcopy(TINY_DENSE_HF)
        del d["text_config"]["intermediate_size"]
        import_hf(d)
    with pytest.raises(DialectError, match="model_type"):
        d = copy.deepcopy(TINY_MOE_HF)
        d["model_type"] = "qwen3_next"
        import_hf(d)
    with pytest.raises(DialectError, match="dialect"):
        import_hf(TINY_MOE_HF, dialect="mcore")


def test_layer_types_derivation_recorded_and_bare_text_config():
    d = copy.deepcopy(TINY_MOE_HF["text_config"])  # a bare text config
    cfg, ad = import_hf_report(d)
    assert ad["layer_types"] == "derived from full_attention_interval=4"
    assert cfg.layers == tiny_configs()["tiny_moe"].layers


def test_the_report_is_provenance_and_never_reaches_the_config():
    cfg, ad = import_hf_report(TINY_MOE_HF)
    assert cfg == import_hf(TINY_MOE_HF)
    assert not hasattr(cfg, "assumed_defaults") and not hasattr(cfg, "dialects")
    assert "vision_config" not in ad  # the tiny literal ships no vision tower
    assert ad["text_config.norm_topk_prob"] is True


# --------------------------------------------------------------------------------------------------
# full_attention_interval: 4 (the released 3:1 hybrid) and 1 (uniform full attention)
# --------------------------------------------------------------------------------------------------


def _dense_hf_at_interval(k: int, num_layers: int = 4) -> dict:
    hf = copy.deepcopy(TINY_DENSE_HF)
    hf["text_config"]["full_attention_interval"] = k
    hf["text_config"]["num_hidden_layers"] = num_layers
    return hf


def test_the_released_hybrid_interval_is_admitted_and_read_back():
    """4 is what the 35B and 9B checkpoints state; nothing about it changed."""
    for cfg in (import_hf(load("qwen3_5_35b_a3b_config.json")), import_hf(load("qwen3_5_9b_config.json"))):
        assert full_attention_interval(cfg) == 4
        assert check_structural_constraints(cfg) == []
    cfg = import_hf(_dense_hf_at_interval(4))
    assert [type(m).__name__ for m, _ in decoder_rows(cfg)] == ["GDN", "GDN", "GDN", "Attn"]
    assert full_attention_interval(cfg) == 4 and check_structural_constraints(cfg) == []


def test_uniform_full_attention_is_admitted():
    """``full_attention_interval=1`` makes every row softmax attention, and the importer takes it.

    A DEVIATION from the v3 profile, which admitted 4 alone: a real HF config can state 1, and it is
    the shape the vLLM prefix-caching / chunked-prefill L3 cases and SGLang's radix-cache case land
    on first, because a model with no GDN rows has no recurrent state to resume.
    """
    cfg = import_hf(_dense_hf_at_interval(1))
    assert [type(m).__name__ for m, _ in decoder_rows(cfg)] == ["Attn"] * 4
    assert full_attention_interval(cfg) == 1
    assert check_structural_constraints(cfg) == []
    validate_config(cfg)
    # the MTP row still mirrors the last decoder row, which is now an attention row
    assert mtp_rows(cfg) == (decoder_rows(cfg)[-1],)


def test_an_interval_this_profile_does_not_admit_is_still_refused():
    """2 is a perfectly well-formed HF value and is NOT admitted: the relaxation is 1 and 4, not any k."""
    assert 2 not in ADMITTED_FULL_ATTENTION_INTERVALS
    with pytest.raises(DialectError, match="structural constraints"):
        import_hf(_dense_hf_at_interval(2))


def test_full_attention_interval_reads_none_for_a_table_it_cannot_name():
    """The reader is what the check is built on, so it is tested on a table the importer refuses."""
    from dataclasses import replace

    hybrid = import_hf(_dense_hf_at_interval(4))
    dec = list(decoder_rows(hybrid))
    scrambled = replace(hybrid, layers=tuple([dec[3], dec[1], dec[2], dec[0]] + list(mtp_rows(hybrid))))
    assert full_attention_interval(scrambled) is None
    assert any("attention_interval" in b for b in check_structural_constraints(scrambled))


def test_a_scrambled_table_is_refused_per_row():
    """Not an interval at all: rows 0 and 3 swapped. Reported against the released 3:1 shape."""
    hf = copy.deepcopy(TINY_DENSE_HF)
    hf["text_config"]["layer_types"] = ["full_attention", "linear_attention", "linear_attention", "linear_attention"]
    with pytest.raises(DialectError, match="attention_interval"):
        import_hf(hf)
