"""L0 (CPU): the SGLang host's install-time refusals (A7 / A8 / A25 / A30 / A31 / A36 / prefix caching /
chunked prefill / capture / unresolved ``auto``s), the RunConfig derivation, and the closed loop that the
deployment ``entry._engine_kwargs_for_model`` builds is exactly the one those refusals admit.

Namespace-shaped ``ServerArgs`` -- sglang is never imported. The gate (``gate_sglang_engine.py``) runs the
same probes against a LIVE ``ServerArgs``, which is what proves the field names are still SGLang's.
"""

import json
from types import SimpleNamespace

import pytest

from isoexec.runtimes.sglang.install import (
    HOST,
    PROFILE_VARIANT,
    install_refusals,
    run_config_from_dict,
    run_config_from_server_args,
    run_config_to_dict,
)
from isoexec.schema import PlacementSpec, RunConfig

ADMISSIBLE = dict(
    enable_deterministic_inference=True,
    rl_on_policy_target=None,
    attention_backend="isoexec",
    prefill_attention_backend=None,
    decode_attention_backend=None,
    sampling_backend="pytorch",
    moe_runner_backend="triton",
    bf16_gemm_backend="torch",
    disable_radix_cache=True,
    chunked_prefill_size=-1,
    enable_hierarchical_cache=False,
    max_running_requests=8,
    enable_lora=False,
    lora_paths=None,
    speculative_algorithm=None,
    enable_custom_logit_processor=False,
    grammar_backend="none",
    tp_size=1,
    pp_size=1,
    dp_size=1,
    ep_size=1,
    enable_dp_attention=False,
    enable_two_batch_overlap=False,
    moe_a2a_backend="none",
    dtype="bfloat16",
    kv_cache_dtype="auto",
    quantization=None,
    disable_cuda_graph=True,
    disable_cuda_graph_padding=True,
    enable_torch_compile=False,
    cuda_graph_backend_prefill=None,
    cuda_graph_backend_decode=None,
)


def _sa(**over):
    d = dict(ADMISSIBLE)
    d.update(over)
    return SimpleNamespace(**d)


def test_mla_sleep_is_admitted_but_prefix_cache_remains_refused():
    from isoexec.models.tests.test_glm4_7_flash import HF
    from isoexec.models.glm4_7_flash import config_from_hf
    cfg = config_from_hf(HF)
    for sleeping in (True, False):
        sa = _sa(enable_memory_saver=sleeping, disable_radix_cache=True)
        assert install_refusals(sa, _rc(), cfg, environ={}) == []
        sa.disable_radix_cache = False
        refused = install_refusals(sa, _rc(), cfg, environ={})
        assert any('prefix-cache lifecycle' in reason for reason in refused)


def _rc(**over):
    base = dict(
        profile_variant=PROFILE_VARIANT,
        precision_variant="bf16_cublaslt",
        host=HOST,
        placement=PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1),
        backward_tier="none",
        capture_regime="none",
    )
    base.update(over)
    return RunConfig(**base)


def test_rl_on_policy_target_must_be_unset(tmp_path):
    """S3: the flag is refused at ANY value, and the deployment this host publishes does not set it.

    ``use_log_softmax_logprob = rl_on_policy_target is not None`` (sglang sampler.py:100) is what routes
    the sampled logprobs through ``log_softmax(logits.bfloat16().div(T).bfloat16())`` (:186-193) instead
    of the contract's fp32 divide (:220) + rowinv ``log_softmax`` (:230-234). At temperature 1.0 with a
    greedy request the branch is not even reached, which is why the difference is invisible to a
    temperature-1 gate and the refusal has to carry it.
    """
    from isoexec.runtimes.sglang import entry

    assert install_refusals(_sa(rl_on_policy_target=None), _rc(), environ={}) == []
    for value in ("isoexec", "fsdp", ""):
        got = install_refusals(_sa(rl_on_policy_target=value), _rc(), environ={})
        assert any("rl-on-policy-target" in r for r in got), (value, got)

    (tmp_path / "config.json").write_text("{}")
    kwargs = entry._engine_kwargs_for_model({}, _cfg_stub(True), str(tmp_path))
    assert "rl_on_policy_target" not in kwargs


def test_max_running_requests_is_pinned_and_a_caller_can_override_it(tmp_path):
    """S6: the pinned bound is what ``wrapper._state_capacity`` sizes the cpr GDN pools from, so it must
    reach the ServerArgs; a caller that names its own value keeps it."""
    from isoexec.runtimes.sglang import entry

    (tmp_path / "config.json").write_text("{}")
    default = entry._engine_kwargs_for_model({}, _cfg_stub(True), str(tmp_path))
    assert default["max_running_requests"] == entry.MAX_RUNNING_REQUESTS_DEFAULT
    named = entry._engine_kwargs_for_model({"max_running_requests": 8}, _cfg_stub(True), str(tmp_path))
    assert named["max_running_requests"] == 8
    # the padding posture is NOT a setdefault: a caller may not turn it back on
    assert (
        entry._engine_kwargs_for_model({"disable_cuda_graph_padding": False}, _cfg_stub(True), str(tmp_path))[
            "disable_cuda_graph_padding"
        ]
        is True
    )


def test_moe_runner_backend_auto_is_no_longer_refused():
    """S7: SGLang resolves ``moe_runner_backend='auto'`` per dispatch, so no deployment value could ever
    make it resolved at install time -- the refusal was unresolvable by design and is deleted. Its sibling
    ``bf16_gemm_backend`` IS a pinnable enum and stays refused (the case above)."""
    assert install_refusals(_sa(moe_runner_backend="auto"), _rc(), environ={}) == []


def test_admissible_deployment_has_no_refusals():
    assert install_refusals(_sa(), _rc(), environ={}) == []


@pytest.mark.parametrize(
    "over,needle",
    [
        ({"enable_deterministic_inference": False}, "deterministic"),
        ({"rl_on_policy_target": "fsdp"}, "rl-on-policy-target"),
        ({"rl_on_policy_target": "isoexec"}, "rl-on-policy-target"),
        ({"attention_backend": None}, "unresolved 'auto'"),
        ({"attention_backend": "torch_native"}, "deterministic allowlist"),
        ({"attention_backend": "triton"}, "no bitwise discharge"),
        ({"decode_attention_backend": "flashinfer"}, "one kernel family"),
        ({"sampling_backend": "flashinfer"}, "pytorch sampler"),
        ({"bf16_gemm_backend": "auto"}, "unresolved 'auto'"),
        ({"bf16_gemm_backend": None}, "unresolved 'auto'"),
        ({"disable_radix_cache": False}, "prefix caching"),
        ({"chunked_prefill_size": 2048}, "chunked prefill"),
        ({"enable_hierarchical_cache": True}, "hierarchical"),
        ({"max_running_requests": None}, "max_running_requests is an unresolved 'auto'"),
        ({"disable_cuda_graph_padding": False}, "cuda-graph batch padding is refused"),
        ({"enable_lora": True}, "A31"),
        ({"lora_paths": ["/x"]}, "A31"),
        ({"speculative_algorithm": "EAGLE"}, "A7"),
        ({"enable_custom_logit_processor": True}, "A30"),
        ({"grammar_backend": "xgrammar"}, "A30"),
        ({"dp_size": 2}, "A8"),
        ({"enable_dp_attention": True}, "A8"),
        ({"pp_size": 2}, "A8"),
        ({"ep_size": 2}, "EP>1"),
        ({"dtype": "float16"}, "A36"),
        ({"kv_cache_dtype": "fp8_e4m3"}, "A36"),
        ({"quantization": "fp8"}, "quantized"),
        ({"disable_cuda_graph": False}, "cuda_graph_backend_decode"),
        ({"enable_two_batch_overlap": True}, "enable_two_batch_overlap"),
        ({"moe_a2a_backend": "deepep"}, "moe_a2a_backend"),
        ({"enable_torch_compile": True}, "torch.compile"),
        ({"cuda_graph_backend_prefill": "tc_piecewise"}, "piecewise"),
    ],
)
def test_each_knob_refuses(over, needle):
    got = install_refusals(_sa(**over), _rc(), environ={})
    assert any(needle in r for r in got), f"{over} -> {got}"


def test_a25_pre_truncation_logprob_env_refuses():
    got = install_refusals(_sa(), _rc(), environ={"SGLANG_RETURN_ORIGINAL_LOGPROB": "1"})
    assert any("A25" in r for r in got)


def test_run_config_disagreement_refuses():
    assert any("placement.tp" in r for r in install_refusals(_sa(tp_size=2), _rc(), environ={}))
    rc = _rc(placement=PlacementSpec(tp=1, ep=2, dp=1, leaves=8, side="engine", etp=1))
    assert any("EP>1" in r for r in install_refusals(_sa(), rc, environ={}))
    assert any("capture_regime" in r for r in install_refusals(_sa(), _rc(capture_regime="full"), environ={}))
    assert any("capture_regime" in r for r in install_refusals(_sa(), _rc(capture_regime="piecewise"), environ={}))
    assert any("is not 'sglang'" in r for r in install_refusals(_sa(), _rc(host="vllm"), environ={}))


def test_padded_vocab_refuses():
    cfg = SimpleNamespace(vocab=2048, padded_vocab=2176)
    assert any("padded vocab" in r for r in install_refusals(_sa(), _rc(), cfg, environ={}))
    ok = SimpleNamespace(vocab=2048, padded_vocab=2048)
    assert install_refusals(_sa(), _rc(), ok, environ={}) == []


def test_run_config_derivation_and_round_trip():
    rc = run_config_from_server_args(_sa(tp_size=2))
    assert (rc.host, rc.profile_variant, rc.capture_regime) == (HOST, PROFILE_VARIANT, "none")
    assert rc.placement.tp == 2 and rc.placement.ep == 1 and rc.placement.dp == 1
    assert run_config_from_dict(run_config_to_dict(rc)) == rc
    from dataclasses import replace

    tempered = replace(rc, score_temperature=0.7)
    assert run_config_from_dict(run_config_to_dict(tempered)) == tempered
    assert run_config_from_server_args(_sa(disable_cuda_graph=False)).capture_regime == "full"
    piecewise = _sa(disable_cuda_graph=False, cuda_graph_backend_prefill="tc_piecewise")
    assert run_config_from_server_args(piecewise).capture_regime == "piecewise"


# ------------------------------------------------------------------------------------------------------
# the closed loop: the kwargs the host publishes are the kwargs the host admits
# ------------------------------------------------------------------------------------------------------


def _cfg_stub(hybrid=True):
    from isoexec.schema import GDN

    mixer = object.__new__(GDN) if hybrid else object()
    mlp = object()
    return SimpleNamespace(layers=((mixer, mlp),), mtp=None, vocab=2048, padded_vocab=2048)


def test_engine_kwargs_are_admissible_by_construction(tmp_path):
    from isoexec.runtimes.sglang import entry

    (tmp_path / "config.json").write_text("{}")
    cfg = _cfg_stub(hybrid=True)
    kwargs = entry._engine_kwargs_for_model({}, cfg, str(tmp_path))
    sa = _sa(**{k: v for k, v in kwargs.items() if k in ADMISSIBLE})
    assert install_refusals(sa, run_config_from_server_args(sa), environ={}) == []
    # every field the refusals read that the kwargs are responsible for pinning
    for key in (
        "enable_deterministic_inference",
        "attention_backend",
        "sampling_backend",
        "moe_runner_backend",
        "bf16_gemm_backend",
        "disable_radix_cache",
        "chunked_prefill_size",
        "disable_cuda_graph",
        "disable_cuda_graph_padding",
        "max_running_requests",
    ):
        assert key in kwargs, key
    assert kwargs["page_size"] == 1  # the geometry the seam gate certified for the torch kernel


def test_json_model_override_args_carry_arch_path_and_text_only(tmp_path):
    from isoexec.runtimes.sglang import entry

    (tmp_path / "config.json").write_text("{}")
    payload = json.loads(
        entry._engine_kwargs_for_model({}, _cfg_stub(True), str(tmp_path))["json_model_override_args"]
    )
    assert payload["architectures"] == [entry.HYBRID_ARCH]
    assert payload["language_model_only"] is True
    assert payload[entry.MODEL_PATH_KEY] == str(tmp_path)
    dense = json.loads(
        entry._engine_kwargs_for_model({}, _cfg_stub(False), str(tmp_path))["json_model_override_args"]
    )
    assert dense["architectures"] == [entry.DENSE_ARCH]


def test_entry_classes_are_named_after_the_architecture():
    from isoexec.runtimes.sglang import entry

    assert {c.__name__ for c in entry.EntryClass} == {entry.DENSE_ARCH, entry.HYBRID_ARCH}
    for c in entry.EntryClass:
        assert c.ARCH == c.__name__


def test_a_config_shaped_standin_is_unknown_not_admitted(tmp_path):
    """M7-S8: `_has_gdn_rows` has three answers, and the third one refuses.

    `install_refusals` and `_engine_kwargs_for_model` both take `cfg: ModelConfig | None`, and both
    are called in tests and harnesses with a config-SHAPED namespace. A namespace is not the canonical
    record, so the GDN question is unanswered -- and unanswered must take the refusing posture, or a
    caller could admit prefix reuse for a hybrid by passing something that merely looks like a config.
    """
    from isoexec.runtimes.sglang import entry
    from isoexec.runtimes.sglang.install import _has_gdn_rows

    assert _has_gdn_rows(None) is None
    assert _has_gdn_rows(SimpleNamespace(vocab=8, padded_vocab=8)) is None
    sa = _sa(disable_radix_cache=False, chunked_prefill_size=2048)
    for cfg in (None, SimpleNamespace(vocab=8, padded_vocab=8)):
        out = install_refusals(sa, _rc(), cfg, environ={})
        assert any("prefix caching" in r for r in out), out
        assert any("chunked prefill" in r for r in out), out
    (tmp_path / "config.json").write_text("{}")
    # `_cfg_stub` is a namespace too, so even its ATTENTION-only shape takes the refusing posture:
    # only the canonical ModelConfig can answer the question, and only a real answer admits.
    for hybrid in (True, False):
        kw = entry._engine_kwargs_for_model({}, _cfg_stub(hybrid), str(tmp_path))
        assert kw["disable_radix_cache"] is True and kw["chunked_prefill_size"] == -1
        assert "max_mamba_cache_size" not in kw
