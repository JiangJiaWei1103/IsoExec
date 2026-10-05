"""CPU tests for vLLM configuration compatibility and execution-mode resolution."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import isoexec.runtimes.vllm.wrapper as wrapper_module
from isoexec.runtimes.vllm.wrapper import (
    ADMITTED_LOGPROBS_MODE,
    AUX_HIDDEN_STATE_SPEC_METHODS,
    HOST,
    PROCESSED_LOGPROBS_MODES,
    PROFILE_VARIANT,
    capture_regime_from_vllm,
    run_config_from_vllm,
)
from isoexec.runtimes.vllm.wrapper import install_refusals as _install_refusals
from isoexec.schema import (
    GDN,
    Attn,
    Mlp,
    ModelConfig,
    PlacementSpec,
    RunConfig,
)


@pytest.fixture(autouse=True)
def _cpr_gdn(monkeypatch):
    """These refusals are the cpr / recurrent state machine's; the SM90 core has its own battery and
    refuses several of the cpr switches this fixture leaves at their defaults."""
    from isoexec.ops import _dispatch

    monkeypatch.setitem(_dispatch.FAMILIES["gdn"].archs, _dispatch.ARCH, None)


def _cfg(*, gdn: bool, moe: bool) -> ModelConfig:
    """A one-row ``ModelConfig`` whose row kinds are the two facts the refusals read."""
    mixer = (
        GDN(num_key_heads=2, num_value_heads=2, key_head_dim=8, value_head_dim=8, conv_kernel=4)
        if gdn
        else Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0)
    )
    mlp = Mlp(intermediate_size=16, num_experts=4, top_k=2) if moe else Mlp(intermediate_size=16)
    return ModelConfig(model_id="tiny", hidden=32, vocab=128, padded_vocab=128, layers=((mixer, mlp),))


CFG_ATTENTION_ONLY = _cfg(gdn=False, moe=False)
CFG_HYBRID_MOE = _cfg(gdn=True, moe=True)


def _vc(cudagraph_mode: Any = "NONE", **over: Any):
    model_config = SimpleNamespace(
        model="/nonexistent/tiny",
        dtype=torch.bfloat16,
        logprobs_mode=ADMITTED_LOGPROBS_MODE,
        max_logprobs=20,
        disable_cascade_attn=True,
    )
    cache_config = SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto", mamba_cache_mode="none")
    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        world_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        all2all_backend="allgather_reducescatter",
        enable_dbo=False,
        ubatch_size=0,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    scheduler_config = SimpleNamespace(enable_chunked_prefill=False, max_num_seqs=8)
    vc = SimpleNamespace(
        model_config=model_config,
        additional_config={},
        cache_config=cache_config,
        parallel_config=parallel_config,
        scheduler_config=scheduler_config,
        compilation_config=SimpleNamespace(
            mode=0, cudagraph_mode=SimpleNamespace(name=cudagraph_mode),
            pass_config=SimpleNamespace(enable_sp=False, sp_min_token_num=None, fuse_gemm_comms=False),
        ),
        structured_outputs_config=SimpleNamespace(backend="auto"),
        lora_config=None,
        kv_transfer_config=None,
        speculative_config=None,
        use_v2_model_runner=False,
    )
    for k, v in over.items():
        obj, attr = k.split(".")
        setattr(getattr(vc, obj), attr, v) if obj != "vc" else setattr(vc, attr, v)
    return vc


def _spec(method="eagle", num_speculative_tokens=3):
    return SimpleNamespace(method=method, num_speculative_tokens=num_speculative_tokens)


def _rc(**over):
    # Controlled heterogeneous constructor patches, including invalid values
    # used by the refusal tests; the actual RunConfig result stays typed.
    base: dict[str, Any] = dict(
        profile_variant=PROFILE_VARIANT,
        precision_variant="bf16_cublaslt",
        host=HOST,
        placement=PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1),
        backward_tier="none",
        capture_regime="none",
    )
    base.update(over)
    return RunConfig(**base)


# Default folder for deployment-posture cases; routing agreement is tested separately.
FOLDER = "isoexec.models.qwen3_5_35b_a3b"


def install_refusals(vllm_config, run_config, cfg=None):
    return _install_refusals(vllm_config, run_config, cfg)


def test_naming_no_model_folder_is_not_a_refusal_any_more():
    """It used to be: the engine required ``additional_config.isoexec.component_model``. The folder
    is now ROUTED from the checkpoint (``models.component_folder_for``), the same fact the carrier
    config is read from, so there is nothing for a deployment to omit. What is still refused -- in
    ``registration.component_model_folder``, where the routing happens rather than in this list --
    is a key that names a different folder than the checkpoint routes to."""
    assert _install_refusals(_vc(), _rc(), CFG_HYBRID_MOE) == []
    assert not hasattr(__import__("isoexec.runtimes.vllm.wrapper", fromlist=["x"]), "model_folder_refusal")


def test_clean_config_admits():
    assert install_refusals(_vc(), _rc(), CFG_HYBRID_MOE) == []
    assert install_refusals(_vc(), _rc(), CFG_ATTENTION_ONLY) == []
    assert install_refusals(_vc(), _rc()) == []  # cfg omitted: still admits a deployment with no DP, no spec


def test_full_distribution_output_is_explicit_and_tp_needs_every_rank_gathered(monkeypatch):
    vc = _vc(**{"model_config.max_logprobs": -1})
    assert any("max_logprobs=-1" in reason for reason in install_refusals(vc, _rc(), CFG_ATTENTION_ONLY))

    vc.additional_config = {"isoexec": {"full_distribution_comparison": True}}
    assert install_refusals(vc, _rc(), CFG_ATTENTION_ONLY) == []

    # TP>1: the sampler hook serves the LogitsProcessor's gathered row, so every rank must hold it.
    vc.parallel_config.tensor_parallel_size = 2
    vc.parallel_config.world_size = 2
    rc = _rc(placement=PlacementSpec(tp=2, ep=1, dp=1, leaves=8, side="engine", etp=2))
    monkeypatch.setattr(wrapper_module, "logits_gather_mode", lambda: "all_gather")
    assert install_refusals(vc, rc, CFG_ATTENTION_ONLY) == []
    for mode in ("gather", "unavailable"):
        monkeypatch.setattr(wrapper_module, "logits_gather_mode", lambda mode=mode: mode)
        reasons = install_refusals(vc, rc, CFG_ATTENTION_ONLY)
        assert any("requires the LogitsProcessor to all-gather" in reason and repr(mode) in reason for reason in reasons)
    # Action-mode (sampled-only) deployments never needed the gathered row: TP>1 stays admitted.
    vc.additional_config = {}
    vc.model_config.max_logprobs = 20
    monkeypatch.setattr(wrapper_module, "logits_gather_mode", lambda: "gather")
    assert install_refusals(vc, rc, CFG_ATTENTION_ONLY) == []


def test_logits_gather_mode_reports_unavailable_without_vllm(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def refuse_vllm(name, *args, **kwargs):
        if name == "vllm.platforms" or name.startswith("vllm.platforms"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_vllm)
    assert wrapper_module.logits_gather_mode() == "unavailable"


def test_run_config_derivation():
    rc = run_config_from_vllm(_vc())
    assert rc.profile_variant == "cpr"
    assert rc.host == HOST and rc.placement.tp == 1 and rc.placement.ep == 1 and rc.capture_regime == "none"
    rc2 = run_config_from_vllm(_vc(cudagraph_mode="FULL_DECODE_ONLY"))
    assert rc2.capture_regime == "full"


def test_capture_regime_maps_every_vllm_cudagraph_mode():
    """vLLM's mode is the authority; the table is the only translation of it in the tree."""
    from isoexec.runtimes.vllm.wrapper import VLLM_CUDAGRAPH_MODE_TO_REGIME

    for name, regime in VLLM_CUDAGRAPH_MODE_TO_REGIME.items():
        vc = _vc(cudagraph_mode=name)
        assert capture_regime_from_vllm(vc) == regime
        assert run_config_from_vllm(vc).capture_regime == regime
    with pytest.raises(ValueError, match="no capture regime"):
        capture_regime_from_vllm(_vc(cudagraph_mode="SOME_NEW_MODE"))


@pytest.mark.parametrize(
    "over, needle",
    [
        ({"vc.lora_config": object()}, "A31"),
        ({"vc.use_v2_model_runner": True}, "Model Runner V2"),
        ({"vc.kv_transfer_config": object()}, "KV connector"),
        ({"model_config.logprobs_mode": "processed_logprobs"}, "AFTER the logit processors"),
        ({"model_config.logprobs_mode": "processed_logits"}, "AFTER the logit processors"),
        ({"model_config.logprobs_mode": "raw_logits"}, "is not a logprob"),
        ({"model_config.max_logprobs": -1}, "max_logprobs=-1"),
        ({"model_config.disable_cascade_attn": False}, "cascade attention"),
        ({"structured_outputs_config.backend": "xgrammar"}, "grammar bitmask"),
        ({"cache_config.cache_dtype": "fp8"}, "A36"),
        ({"cache_config.cache_dtype": "nvfp4"}, "A36"),
        ({"model_config.dtype": torch.float16}, "A36"),
        ({"parallel_config.world_size": 2}, "worker world"),
        ({"parallel_config.enable_expert_parallel": True}, "expert parallelism"),
        ({"parallel_config.enable_eplb": True}, "expert parallelism"),
        ({"parallel_config.enable_dbo": True}, "dual batch overlap"),
        ({"parallel_config.decode_context_parallel_size": 2}, "context parallelism"),
        ({"parallel_config.prefill_context_parallel_size": 2}, "context parallelism"),
    ],
)
def test_each_refusal(over, needle):
    out = install_refusals(_vc(**over), _rc(), CFG_HYBRID_MOE)
    assert any(needle in r for r in out), (needle, out)


def test_the_processed_modes_are_exactly_the_wheels_non_raw_ones():
    """Check processed logprob modes explicitly when the installed wheel exports no shared constant."""
    model = pytest.importorskip("vllm.config.model", reason="the literal is a claim about the pinned wheel")
    import typing

    declared = set(typing.get_args(model.LogprobsMode))
    assert declared == set(PROCESSED_LOGPROBS_MODES) | {ADMITTED_LOGPROBS_MODE, "raw_logits"}, declared


def test_the_blanket_logit_processor_refusal_is_gone():
    """Raw logprobs must remain independent of sampling-only logit processors."""
    vc = _vc()
    vc.model_config.logits_processors = ["my.pkg.MyLogitsProcessor"]
    assert install_refusals(vc, _rc(), CFG_HYBRID_MOE) == []


def _prefix_cached(mamba_cache_mode="align", chunked=True):
    return _vc(
        **{
            "cache_config.enable_prefix_caching": True,
            "cache_config.mamba_cache_mode": mamba_cache_mode,
            "scheduler_config.enable_chunked_prefill": chunked,
        }
    )


def _non_gdn_refusals(out):
    """Everything except the GDN state machine's own answer, which the next test covers on its own."""
    return [r for r in out if not r.startswith("engine args:")]


def test_the_mamba_lattice_conditions_on_prefix_caching():
    """Validate the Mamba cache layout required by prefix caching."""
    assert _non_gdn_refusals(install_refusals(_prefix_cached(), _rc(), CFG_HYBRID_MOE)) == []
    # chunked prefill on its own, no prefix caching: no lattice condition applies at all.
    chunked_only = _vc(**{"scheduler_config.enable_chunked_prefill": True})
    assert _non_gdn_refusals(install_refusals(chunked_only, _rc(), CFG_HYBRID_MOE)) == []
    # ... but 'all' is a lattice this host's chunk-anchored state machine does not produce,
    assert any("align lattice" in r for r in install_refusals(_prefix_cached("all"), _rc(), CFG_HYBRID_MOE))
    # ... 'none' with prefix caching on means the attention rows reuse a prefix the GDN rows did not,
    assert any("align lattice" in r for r in install_refusals(_prefix_cached("none"), _rc(), CFG_HYBRID_MOE))
    # ... and align without chunked prefill has no scheduler-step boundary to cache at.
    assert any(
        "requires chunked prefill" in r for r in install_refusals(_prefix_cached(chunked=False), _rc(), CFG_HYBRID_MOE)
    )


def test_the_gdn_state_machine_still_owns_prefix_caching_over_gdn_rows(monkeypatch):
    """Delegate GDN prefix-cache compatibility to the recurrent state implementation."""
    # Isolate the alternative GDN composition from the SM90-only configuration in this fixture.
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    cpr = install_refusals(_prefix_cached(), _rc(), CFG_HYBRID_MOE)
    assert any(r.startswith("engine args:") and "enable_prefix_caching" in r for r in cpr), cpr

    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "recurrent")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "1")
    assert install_refusals(_prefix_cached(), _rc(), CFG_HYBRID_MOE) == []


def test_prefix_caching_over_attention_only_rows_needs_no_mamba_lattice(monkeypatch):
    """Attention-only prefix caching must not require a GDN state layout."""
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    vc = _vc(**{"cache_config.enable_prefix_caching": True})
    assert install_refusals(vc, _rc(), CFG_ATTENTION_ONLY) == []


def _cfg_rows(n: int, *, tied: bool = False) -> ModelConfig:
    """An ``n``-row attention-only config (pipeline stages are planned over decoder rows)."""
    row = (Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0), Mlp(intermediate_size=16))
    return ModelConfig(model_id="tiny", hidden=32, vocab=128, padded_vocab=128, tied_head=tied, layers=(row,) * n)


def _pp(pp: int, *, tp: Any = 1, world: Any = None, **over: Any):
    return _vc(
        **{
            "parallel_config.pipeline_parallel_size": pp,
            "parallel_config.tensor_parallel_size": tp,
            "parallel_config.world_size": tp * pp if world is None else world,
            **over,
        }
    )


def test_engine_pipeline_parallel_is_admitted_as_a_stage_partition():
    assert install_refusals(_pp(2), _rc(), _cfg_rows(4)) == []
    assert install_refusals(_pp(4), _rc(), _cfg_rows(4)) == []


def test_engine_pipeline_parallel_refuses_what_a_stage_cut_cannot_express():
    tied = install_refusals(_pp(2), _rc(), _cfg_rows(4, tied=True))
    # A declared tie is now admitted: the real component checkpoint loader and
    # canonical receiver allocate/load/write the terminal alias (separate CPU
    # data-path proof lives in test_execution_profile_cpu.py).
    assert tied == []
    too_many = install_refusals(_pp(3), _rc(), _cfg_rows(2))
    assert any("exceeds the model's 2 decoder rows" in r for r in too_many), too_many
    unknown_rows = install_refusals(_pp(2), _rc())  # cfg omitted: the stages cannot be planned
    assert any("plans its stages from the model's rows" in r for r in unknown_rows), unknown_rows
    draft = install_refusals(_pp(2, **{"vc.speculative_config": _spec()}), _rc(), _cfg_rows(4))
    assert any("speculative decoding under engine pipeline parallel" in r for r in draft), draft


def test_the_worker_world_is_tp_times_pp():
    short = install_refusals(_pp(2, world=1), _rc(), _cfg_rows(4))
    assert any("must be exactly TP x PP (1 x 2)" in r for r in short), short
    long = install_refusals(_pp(2, world=4), _rc(), _cfg_rows(4))
    assert any("must be exactly TP x PP (1 x 2)" in r for r in long), long


def test_the_host_declares_pipeline_support_the_way_vllm_asks_for_it():
    """``supports_pp`` on the class, a ``make_empty_intermediate_tensors`` attribute and a ``forward``
    that accepts ``intermediate_tensors`` (vllm/model_executor/models/interfaces.py::supports_pp)."""
    import inspect

    from isoexec.runtimes.vllm.wrapper import UnifiedModelVLLMHybridWrapper, UnifiedModelVLLMWrapper

    for cls in (UnifiedModelVLLMWrapper, UnifiedModelVLLMHybridWrapper):
        assert cls.supports_pp is True
        assert callable(getattr(cls, "make_empty_intermediate_tensors"))
        assert "intermediate_tensors" in inspect.signature(cls.forward).parameters


def test_speculative_decoding_is_refused_over_gdn_rows_and_admitted_without_them():
    hybrid = install_refusals(_vc(**{"vc.speculative_config": _spec()}), _rc(), CFG_HYBRID_MOE)
    assert any("A7" in r and "recurrent state" in r for r in hybrid)
    assert install_refusals(_vc(**{"vc.speculative_config": _spec()}), _rc(), CFG_ATTENTION_ONLY) == []


@pytest.mark.parametrize("method", AUX_HIDDEN_STATE_SPEC_METHODS)
def test_aux_hidden_state_speculation_is_refused_even_without_gdn_rows(method):
    """The runner would unpack ``forward``'s return as a 2-tuple; ours returns one tensor."""
    out = install_refusals(_vc(**{"vc.speculative_config": _spec(method=method)}), _rc(), CFG_ATTENTION_ONLY)
    assert any("auxiliary hidden states" in r for r in out), out


def test_an_absent_config_refuses_the_row_dependent_features_rather_than_admitting_them():
    """``cfg=None`` means "which rows this model has was not established here"; that refuses."""
    assert any("A7" in r for r in install_refusals(_vc(**{"vc.speculative_config": _spec()}), _rc()))
    assert any("A8" in r for r in install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc()))


def test_engine_data_parallel_refuses_for_two_different_reasons():
    moe = install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc(), CFG_HYBRID_MOE)
    assert any("fixed-order" in r for r in moe), moe
    dense = install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc(), CFG_ATTENTION_ONLY)
    assert any("ISOEXEC_ENGINE_DENSE_DP" in r for r in dense), dense


def test_dense_engine_data_parallel_is_admitted_only_with_the_declared_flag(monkeypatch):
    monkeypatch.setenv("ISOEXEC_ENGINE_DENSE_DP", "1")
    dense = install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc(), CFG_ATTENTION_ONLY)
    assert not any("A8" in r for r in dense), dense
    # The flag never admits MoE under DP: the expert combine order is not fixed across replicas.
    moe = install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc(), CFG_HYBRID_MOE)
    assert any("fixed-order" in r for r in moe), moe
    monkeypatch.delenv("ISOEXEC_ENGINE_DENSE_DP")
    refused = install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc(), CFG_ATTENTION_ONLY)
    assert any("A8" in r for r in refused), refused


def test_async_scheduling_is_not_read_at_all():
    """Async scheduling must not alter numerical compatibility checks."""
    vc = _vc()
    assert not hasattr(vc.scheduler_config, "async_scheduling")
    assert install_refusals(vc, _rc(), CFG_HYBRID_MOE) == []


def test_run_config_refusals():
    assert any(
        "placement.tp" in r
        for r in install_refusals(_vc(), _rc(placement=PlacementSpec(tp=2, ep=1, dp=1, leaves=8, side="engine", etp=2)))
    )
    # EP on this host is its own dispatch over the engine's DP ranks: an EP degree that is not
    # DP x TP (here 2 over a single DP rank), on a model whose rows are unknown, refuses twice.
    reasons = install_refusals(_vc(), _rc(placement=PlacementSpec(tp=1, ep=2, dp=1, leaves=8, side="engine", etp=1)))
    assert any("must equal data_parallel_size x tensor_parallel_size" in r for r in reasons)
    assert any("needs a model with MoE rows" in r for r in reasons)
    assert any("host" in r for r in install_refusals(_vc(), _rc(host="sglang")))
    # Reject differences between requested and resolved engine settings.
    assert any(
        "disagrees with the regime this engine resolved" in r
        for r in install_refusals(_vc(cudagraph_mode="FULL_DECODE_ONLY"), _rc(capture_regime="none"))
    )
    assert any(
        "disagrees with the regime this engine resolved" in r
        for r in install_refusals(_vc(cudagraph_mode="NONE"), _rc(capture_regime="full"))
    )


def test_full_capture_is_admitted():
    """Allow supported full CUDA graph capture."""
    for mode in ("FULL", "FULL_DECODE_ONLY"):
        vc = _vc(cudagraph_mode=mode)
        rc = run_config_from_vllm(vc)
        assert rc.capture_regime == "full"
        assert install_refusals(vc, rc, CFG_HYBRID_MOE) == [], mode


def test_piecewise_capture_is_refused_for_the_compiler_not_the_capture():
    """Reject piecewise capture because it changes the compiler's numerical path."""
    for mode in ("PIECEWISE", "FULL_AND_PIECEWISE"):
        vc = _vc(cudagraph_mode=mode)
        rc = run_config_from_vllm(vc)
        assert rc.capture_regime == "piecewise"
        got = install_refusals(vc, rc, CFG_HYBRID_MOE)
        assert any("piecewise" in r and "VLLM_COMPILE" in r for r in got), (mode, got)


def test_eager_is_still_admitted():
    assert run_config_from_vllm(_vc()).capture_regime == "none"
    assert install_refusals(_vc(), _rc(), CFG_HYBRID_MOE) == []


def test_no_enforce_eager_is_read_off_the_config():
    """Derive capture mode from the resolved CUDA graph configuration."""
    for mode, regime in (("NONE", "none"), ("FULL_DECODE_ONLY", "full"), ("FULL", "full")):
        vc = _vc(cudagraph_mode=mode)
        assert not hasattr(vc.model_config, "enforce_eager")
        assert capture_regime_from_vllm(vc) == regime
        assert install_refusals(vc, _rc(capture_regime=regime), CFG_HYBRID_MOE) == [], mode


def test_engine_kwargs_keep_the_capture_mode_and_eager_request_consistent():
    """An inherited enforce_eager flag cannot silently defeat declared decode capture."""
    from isoexec.runtimes.vllm.registration import DEFAULT_CUDAGRAPH_MODE, _engine_kwargs_for_model

    out = _engine_kwargs_for_model({"enforce_eager": True}, CFG_ATTENTION_ONLY)
    assert out["enforce_eager"] is False
    assert out["compilation_config"] == {
        "mode": 0, "cudagraph_mode": DEFAULT_CUDAGRAPH_MODE, "cudagraph_num_of_warmups": 1,
    }
    eager = _engine_kwargs_for_model({"enforce_eager": False}, CFG_ATTENTION_ONLY, cudagraph_mode="NONE")
    assert eager["enforce_eager"] is True
    assert eager["compilation_config"]["cudagraph_mode"] == "NONE"
    kept = _engine_kwargs_for_model(
        {"compilation_config": {"cudagraph_num_of_warmups": 3, "mode": 3}}, CFG_ATTENTION_ONLY
    )
    assert kept["compilation_config"]["cudagraph_num_of_warmups"] == 3
    assert kept["compilation_config"]["mode"] == 0


def test_engine_kwargs_pass_prefix_caching_and_chunked_prefill_through():
    from isoexec.runtimes.vllm.registration import (
        MAMBA_CACHE_MODE_WITH_PREFIX_CACHING,
        MAMBA_SSM_CACHE_DTYPE,
        _engine_kwargs_for_model,
    )

    off = _engine_kwargs_for_model({}, CFG_HYBRID_MOE)
    assert off["enable_prefix_caching"] is False and off["enable_chunked_prefill"] is False
    assert "mamba_cache_mode" not in off  # vLLM resets it to 'none' with prefix caching off
    assert off["mamba_ssm_cache_dtype"] == MAMBA_SSM_CACHE_DTYPE
    on = _engine_kwargs_for_model({}, CFG_HYBRID_MOE, enable_prefix_caching=True, enable_chunked_prefill=True)
    assert on["enable_prefix_caching"] is True and on["enable_chunked_prefill"] is True
    assert on["mamba_cache_mode"] == MAMBA_CACHE_MODE_WITH_PREFIX_CACHING
    # an attention-only model has no mamba pages at all, so neither mamba key is written
    dense = _engine_kwargs_for_model({}, CFG_ATTENTION_ONLY, enable_prefix_caching=True)
    assert "mamba_cache_mode" not in dense and "mamba_ssm_cache_dtype" not in dense


def test_refusals_accumulate():
    out = install_refusals(_vc(**{"vc.lora_config": object(), "model_config.logprobs_mode": "processed_logits"}), _rc())
    assert len(out) >= 2




def _moe_only_cfg() -> ModelConfig:
    from isoexec.schema import Attn, Mlp

    attn = Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0)
    return ModelConfig(
        model_id="tiny", hidden=32, vocab=128, padded_vocab=128,
        layers=((attn, Mlp(intermediate_size=16, num_experts=4, top_k=2)),),
    )


def _ep_vc(**over):
    base = {
        "parallel_config.data_parallel_size": 2,
        "model_config.is_moe": True,
        "vc.additional_config": {"isoexec": {"engine_ep": 2}},
    }
    base.update(over)
    return _vc(**base)


def _ep_rc(ep=2, dp=2, tp=1):
    return _rc(placement=PlacementSpec(tp=tp, ep=ep, dp=dp, leaves=8, side="engine", etp=1 if ep > 1 else tp))


def test_run_config_carries_the_owned_engine_ep_degree():
    rc = wrapper_module.run_config_from_vllm(_ep_vc())
    assert (rc.placement.ep, rc.placement.dp, rc.placement.tp, rc.placement.etp) == (2, 2, 1, 1)
    plain = wrapper_module.run_config_from_vllm(_vc(**{"parallel_config.data_parallel_size": 2}))
    assert (plain.placement.ep, plain.placement.dp) == (1, 1), "dense DP replicas stay independent placements"


def test_data_parallel_over_moe_is_admitted_only_with_this_hosts_expert_parallelism():
    assert install_refusals(_ep_vc(), _ep_rc(), _moe_only_cfg()) == []
    # without the owned EP the old refusal stands, and it now says what would lift it
    reasons = install_refusals(_vc(**{"parallel_config.data_parallel_size": 2}), _rc(), _moe_only_cfg())
    assert any("non-fixed-order" in r and "engine_ep = DP x TP = 2" in r for r in reasons)
    # vLLM must classify the checkpoint as MoE, or its DP cores run independently
    reasons = install_refusals(_ep_vc(**{"model_config.is_moe": False}), _ep_rc(), _moe_only_cfg())
    assert any("does not classify this checkpoint as MoE" in r for r in reasons)
    # vLLM's own expert parallelism stays refused even next to ours
    reasons = install_refusals(_ep_vc(**{"parallel_config.enable_expert_parallel": True}), _ep_rc(), _moe_only_cfg())
    assert any("vLLM's own expert parallelism is refused" in r for r in reasons)


@pytest.mark.parametrize(
    "over, rc, needle",
    [
        ({"parallel_config.data_parallel_size": 1}, (2, 1, 1), "must equal data_parallel_size x tensor_parallel_size"),
        ({"vc.speculative_config": SimpleNamespace(method="eagle", num_speculative_tokens=3)}, (2, 2, 1), "speculative decoding has no gate"),
        ({"cache_config.enable_prefix_caching": True}, (2, 2, 1), "qualified without prefix caching"),
    ],
)
def test_owned_engine_expert_parallelism_refuses_what_it_has_no_gate_for(over, rc, needle):
    reasons = install_refusals(_ep_vc(**over), _ep_rc(*rc), _moe_only_cfg())
    assert any(needle in r for r in reasons), (needle, reasons)


def test_owned_engine_expert_parallelism_allows_independent_pipeline_stages_in_eager():
    from dataclasses import replace

    cfg = _moe_only_cfg()
    assert cfg.layers is not None
    cfg = replace(cfg, layers=cfg.layers * 2)
    engine = _ep_vc(**{"parallel_config.tensor_parallel_size": 2,
                       "parallel_config.pipeline_parallel_size": 2,
                       "parallel_config.world_size": 4,
                       "vc.additional_config": {"isoexec": {"engine_ep": 4}}})
    # Configuration admission only; real CPU collectives/adjoints are covered
    # separately and actual GPU kernel qualification remains required.
    assert install_refusals(engine, _ep_rc(4, 2, 2), cfg) == []


def test_owned_engine_expert_parallelism_admits_vllms_default_chunked_prefill():
    """I06-a01 refused itself: chunked prefill is the V1 default every qualified deployment runs with."""
    assert install_refusals(_ep_vc(**{"scheduler_config.enable_chunked_prefill": True}), _ep_rc(), _moe_only_cfg()) == []


def test_owned_engine_expert_parallelism_is_eager_only_and_needs_moe_rows():
    reasons = install_refusals(_ep_vc(cudagraph_mode="FULL_DECODE_ONLY"), _ep_rc(), _moe_only_cfg())
    assert any("qualified eager only" in r for r in reasons)
    reasons = install_refusals(_ep_vc(), _ep_rc(), CFG_ATTENTION_ONLY)
    assert any("needs a model with MoE rows" in r for r in reasons)


def test_the_live_ep_group_must_be_dp_major_tp_minor():
    check = wrapper_module.engine_ep_rank_refusal
    assert check(2, 2, 1, dp_rank=1, tp_rank=0, ep_world=2, ep_rank=1) is None
    assert check(4, 2, 2, dp_rank=1, tp_rank=1, ep_world=4, ep_rank=3) is None
    reason = check(2, 1, 1, dp_rank=0, tp_rank=0, ep_world=1, ep_rank=0)
    assert reason is not None and "must equal" in reason
    reason = check(2, 2, 1, dp_rank=0, tp_rank=0, ep_world=4, ep_rank=0)
    assert reason is not None and "live EP group has world 4" in reason
    # a TP-major group would give DP rank 1 / TP rank 0 the EP rank 1 instead of 2
    reason = check(4, 2, 2, dp_rank=1, tp_rank=0, ep_world=4, ep_rank=1)
    assert reason is not None and "DP-major, TP-minor" in reason


def _fake_vllm_groups(monkeypatch, *, tp=(1, 0), dp=(2, 1), ep=(2, 1)):
    """``vllm.distributed`` stand-in: three group coordinators with the fields the host reads."""
    import sys
    import types

    def group(world, rank):
        return SimpleNamespace(world_size=world, rank_in_group=rank, device_group=object(), ranks=list(range(world)))

    fake = types.ModuleType("vllm.distributed")
    tp_group, dp_group, ep_group = group(*tp), group(*dp), group(*ep)
    setattr(fake, "get_tp_group", lambda: tp_group)
    setattr(fake, "get_dp_group", lambda: dp_group)
    setattr(fake, "get_ep_group", lambda: ep_group)
    context = group(1, 0)
    setattr(fake, "get_pcp_group", lambda: context)
    setattr(fake, "get_dcp_group", lambda: context)
    setattr(fake, "get_world_group", lambda: SimpleNamespace(world_size=ep[0], rank=ep[1], ranks=list(range(ep[0]))))
    parent = sys.modules.get("vllm") or types.ModuleType("vllm")
    monkeypatch.setitem(sys.modules, "vllm", parent)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake)


def _ep_host(cfg=None):
    """Just enough of the wrapper to run its placement builder unbound."""
    cls = next(
        c for c in vars(wrapper_module).values()
        if isinstance(c, type) and "_expert_parallel_placement" in vars(c)
    )
    host = SimpleNamespace(cfg=cfg or _moe_only_cfg())
    host.cfg_experts = lambda: cls.cfg_experts(host)
    return cls, host


def test_the_live_expert_parallel_placement_is_vllms_ep_group(monkeypatch, capsys):
    from isoexec.schema import Axis

    _fake_vllm_groups(monkeypatch)
    cls, host = _ep_host()
    spec = PlacementSpec(tp=1, ep=2, dp=2, leaves=8, side="engine", etp=1)
    placement = cls._expert_parallel_placement(host, spec, Axis(1, 0, None))
    assert (placement.ep.size, placement.ep.rank, placement.dp.size, placement.dp.rank) == (2, 1, 2, 1)
    assert placement.tp.size == 1 and placement.etp.size == 1 and placement.ep.group is not None
    assert placement.dp.group is not None  # Destination census validates the actual native DP group.
    from isoexec.runtimes.vllm.participants import worker_identity
    worker = SimpleNamespace(rank=0, distributed_init_method="tcp://fixture:1",
                             vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(
                                 world_size=1, nnodes=1, data_parallel_size=2, data_parallel_index=1,
                                 data_parallel_master_ip="fixture", data_parallel_master_port=1,
                                 enable_elastic_ep=False, distributed_executor_backend="mp")))
    assert worker_identity(worker, placement)["participant"]["dp"] == [1, 2]
    line = capsys.readouterr().out
    assert "[ISOEXEC-ENGINE-EP] OWNER" in line and "ep_rank=1 ep=2 dp_rank=1 dp=2" in line and "experts=[2,4) of=4" in line


def test_the_live_expert_parallel_placement_refuses_a_group_it_cannot_number(monkeypatch):
    from isoexec.runtimes.engine_ops import BindingError
    from isoexec.schema import Axis

    cls, host = _ep_host()
    spec = PlacementSpec(tp=1, ep=2, dp=2, leaves=8, side="engine", etp=1)
    _fake_vllm_groups(monkeypatch, ep=(4, 1))
    with pytest.raises(BindingError, match="live EP group has world 4"):
        cls._expert_parallel_placement(host, spec, Axis(1, 0, None))
    _fake_vllm_groups(monkeypatch, dp=(2, 0), ep=(2, 1))
    with pytest.raises(BindingError, match="DP-major, TP-minor"):
        cls._expert_parallel_placement(host, spec, Axis(1, 0, None))
    # three owners cannot split four experts evenly
    _fake_vllm_groups(monkeypatch, dp=(3, 1), ep=(3, 1))
    with pytest.raises(BindingError, match="do not divide"):
        cls._expert_parallel_placement(host, PlacementSpec(tp=1, ep=3, dp=3, leaves=8, side="engine", etp=1), Axis(1, 0, None))
