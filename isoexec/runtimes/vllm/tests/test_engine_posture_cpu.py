"""The actor's declared configuration and standalone gates resolve through one builder."""

from dataclasses import replace

import pytest

from isoexec import api
from isoexec.runtimes.vllm import registration
from isoexec.schema import GDN, Mlp, ModelConfig
from isoexec.config import IsoExecConfig


@pytest.fixture
def model_config(monkeypatch):
    monkeypatch.setattr(registration, "register_plugin", lambda: None)
    mixer = GDN(
        num_key_heads=2,
        num_value_heads=2,
        key_head_dim=8,
        value_head_dim=8,
        conv_kernel=4,
    )
    return ModelConfig(
        model_id="tiny",
        hidden=32,
        vocab=128,
        padded_vocab=128,
        layers=((mixer, Mlp(intermediate_size=16)),),
    )


@pytest.mark.parametrize("size", [10240, 16384])
@pytest.mark.parametrize("mode", ["NONE", "FULL_DECODE_ONLY"])
def test_production_config_matches_explicit_gate_configuration(model_config, size, mode):
    declared = IsoExecConfig(
        enable_chunked_prefill=True,
        cudagraph_mode=mode,
        max_model_len=size,
        max_num_batched_tokens=size,
    )
    initial = {
        "max_model_len": 2048,
        "max_num_batched_tokens": 4096,
        "max_num_seqs": 640,
        "additional_config": {"isoexec": {"score_temperature": 1.0}},
    }
    actor = api.register("vllm", cfg=model_config, engine_kwargs=initial, isoexec_config=declared)
    gate = api.register(
        "vllm",
        cfg=model_config,
        engine_kwargs={
            **initial,
            "max_model_len": size,
            "max_num_batched_tokens": size,
        },
        enable_chunked_prefill=True,
        cudagraph_mode=mode,
    )
    assert actor == gate
    assert actor["enforce_eager"] is (mode == "NONE")
    assert actor["compilation_config"]["mode"] == 0
    assert actor["compilation_config"]["cudagraph_num_of_warmups"] >= 1
    assert actor["logprobs_mode"] == "raw_logprobs"
    assert initial["max_model_len"] == 2048


def test_false_and_zero_are_explicit_and_never_inherit_environment(model_config, monkeypatch):
    for name in (
        "ISOEXEC_ENABLE_PREFIX_CACHE",
        "ISOEXEC_ENABLE_CUDAGRAPH",
        "ISOEXEC_GDN_CHUNKED_PREFILL",
        "ISOEXEC_MAX_MODEL_LEN",
    ):
        monkeypatch.setenv(name, "1")
    result = api.register(
        "vllm",
        cfg=model_config,
        isoexec_config=IsoExecConfig(),
        engine_kwargs={"max_model_len": 2048, "max_num_batched_tokens": 4096},
    )
    assert result["enable_prefix_caching"] is False
    assert result["enable_chunked_prefill"] is False
    assert result["enforce_eager"] is True
    assert result["max_model_len"] == 2048
    assert result["max_num_batched_tokens"] == 4096


@pytest.mark.parametrize("field", ["max_model_len", "max_num_batched_tokens"])
def test_negative_budget_refuses(model_config, field):
    with pytest.raises(api.ApiError, match=field):
        api.register(
            "vllm",
            cfg=model_config,
            isoexec_config=replace(IsoExecConfig(), **{field: -1}),
        )


def test_compiler_generated_capture_mode_refuses(model_config):
    with pytest.raises(ValueError, match="cudagraph_mode"):
        api.register("vllm", cfg=model_config, cudagraph_mode="FULL_AND_PIECEWISE")



def test_score_temperature_is_delivered_without_mutating_existing_options(model_config):
    initial = {"additional_config": {"other_plugin": {"keep": True}}}
    result = api.register("vllm", cfg=model_config, engine_kwargs=initial,
                          isoexec_config=IsoExecConfig(score_temperature=0.7))
    assert result["additional_config"] == {
        "other_plugin": {"keep": True}, "isoexec": {"score_temperature": 0.7}}
    assert initial == {"additional_config": {"other_plugin": {"keep": True}}}


def test_full_distribution_mode_is_delivered_explicitly(model_config):
    result = api.register(
        "vllm",
        cfg=model_config,
        engine_kwargs={"max_logprobs": -1},
        isoexec_config=IsoExecConfig(full_distribution_comparison=True),
    )

    assert result["max_logprobs"] == -1
    assert result["additional_config"]["isoexec"]["full_distribution_comparison"] is True
