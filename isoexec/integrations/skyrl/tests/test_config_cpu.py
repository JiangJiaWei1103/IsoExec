from types import SimpleNamespace as NS
from typing import Any, cast
import pytest
import torch
from isoexec.checks import Refusal
from isoexec.integrations.skyrl.audit import require_comparison, check_difference
from isoexec.integrations.skyrl.config import resolve


@pytest.fixture(autouse=True)
def legacy_execution_profile(monkeypatch):
    # These option-resolution tests supply config_for stubs, not checkpoints.
    # Package discovery is covered by test_model_folder_cpu and test_v2_config_cpu.
    monkeypatch.setattr("isoexec.integrations.skyrl.config.dependencies.check", lambda **kwargs: [])
    monkeypatch.setattr("isoexec.integrations.skyrl.model_folder.execution_profile", lambda *_args: None)
    # Native dependency admission is independent of these option-resolution tests.
    monkeypatch.setattr("isoexec.integrations.skyrl.config.dependencies.check", lambda **_kwargs: [])


def resolved(cfg):
    result = resolve(cfg)
    assert result is not None, "These cases explicitly enable the integration"
    return result


def test_mla_sleep_selection_is_scoped_to_isoexec(monkeypatch):
    from isoexec.integrations.skyrl.config import preserve_weights_on_sleep
    from isoexec.schema import MLA

    mla = MLA(num_q_heads=4, q_lora_rank=8, kv_lora_rank=8,
              qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, rope_theta=10000)
    monkeypatch.setattr("isoexec.models.config_for", lambda path, **_kwargs: NS(layers=[(mla, None)]))
    cfg = config()
    assert preserve_weights_on_sleep(cfg)
    cfg.enable_isoexec = False
    assert not preserve_weights_on_sleep(cfg)
    cfg.enable_isoexec = True
    monkeypatch.setattr("isoexec.models.config_for", lambda path, **_kwargs: NS(layers=[(object(), None)]))
    assert not preserve_weights_on_sleep(cfg)


def config():
    mc = NS(
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        moe_enable_routing_replay=False,
        freeze_moe_router=False,
    )
    policy = NS(
        use_torch_compile=False,
        megatron_config=mc,
        model=NS(path="tiny", lora=NS(rank=0), fake_int4_qat=NS(enabled=False)),
    )
    trainer = NS(
        algorithm=NS(temperature=None),
        strategy="megatron",
        bf16=True,
        remove_microbatch_padding=True,
        policy=policy,
        mtp=NS(enabled=False),
        fused_lm_head_logprob=False,
        recompute_old_logprobs_per_minibatch=True,
    )
    engine = NS(
        backend="vllm",
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        fp8_weight_sync_mode=None,
        weight_sync_backend="nccl",
        engine_init_kwargs={},
        tensor_parallel_size=4,
        data_parallel_size=1,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        enforce_eager=False,
        max_num_batched_tokens=4096,
        model_dtype="bfloat16",
    )
    return NS(enable_isoexec=True, isoexec_model=None, trainer=trainer,
              generator=NS(inference_engine=engine, sampling_params=NS(temperature=1.0)))


def test_configuration_preserves_parallel_and_capture(monkeypatch):
    monkeypatch.setattr("isoexec.models.config_for", lambda model, **_kwargs: NS(layers=(), mtp=None))
    cfg = config()
    result = resolved(cfg)
    assert result.engine_tp == 4 and result.cudagraph_mode == "FULL_DECODE_ONLY"
    assert result.logprob_bound == 0 and result.enable_chunked_prefill
    cfg.generator.inference_engine.enforce_eager = True
    assert resolved(cfg).cudagraph_mode == "NONE"


def test_trainer_pipeline_parallelism_is_left_to_the_mesh_validator(monkeypatch):
    """PP>1 resolves here (the mesh and the Megatron host own its admission); nonsense still refuses,
    and the dimensions this level DOES pin keep refusing."""
    monkeypatch.setattr("isoexec.models.config_for", lambda model, **_kwargs: NS(layers=(), mtp=None))
    cfg = config()
    cfg.trainer.policy.megatron_config.pipeline_model_parallel_size = 2
    assert resolved(cfg).engine_tp == 4
    for bad in (0, -1, True, "2", None):
        cfg.trainer.policy.megatron_config.pipeline_model_parallel_size = bad
        with pytest.raises(ValueError, match="pipeline_model_parallel_size"):
            resolved(cfg)
    # Context parallelism resolves at degree 2 (shard() judges the model's rows); other degrees refuse.
    cfg.trainer.policy.megatron_config.pipeline_model_parallel_size = 2
    cfg.trainer.policy.megatron_config.context_parallel_size = 2
    assert resolved(cfg).engine_tp == 4
    for bad in (0, 3, 4, True, "2", None):
        cfg.trainer.policy.megatron_config.context_parallel_size = bad
        with pytest.raises(ValueError, match="context_parallel_size in \\(1, 2\\)"):
            resolved(cfg)


def test_full_distribution_mode_is_forwarded_to_isoexec(monkeypatch):
    monkeypatch.setattr("isoexec.models.config_for", lambda model, **_kwargs: NS(layers=(), mtp=None))
    cfg = config()
    cfg.trainer.rollout_logprob_comparison = "full"

    assert resolved(cfg).full_distribution_comparison is True


def test_full_distribution_requires_native_minibatch_recompute(monkeypatch):
    monkeypatch.setattr("isoexec.models.config_for", lambda model, **_kwargs: NS(layers=(), mtp=None))
    cfg = config()
    cfg.trainer.rollout_logprob_comparison = "full"
    cfg.trainer.recompute_old_logprobs_per_minibatch = False

    with pytest.raises(ValueError, match="recompute_old_logprobs_per_minibatch=true"):
        resolved(cfg)

    cfg.trainer.rollout_logprob_comparison = "action"
    assert resolved(cfg).full_distribution_comparison is False


def test_unsupported_model_and_backend_fail_before_build(monkeypatch):
    cfg = config()
    cfg.trainer.strategy = "fsdp"
    with pytest.raises(ValueError, match="trainer.strategy"):
        resolved(cfg)
    cfg.trainer.strategy = "megatron"

    def refused(model, **_kwargs):
        raise ValueError("unsupported model")

    monkeypatch.setattr("isoexec.models.config_for", refused)
    with pytest.raises(ValueError, match="unsupported model"):
        resolved(cfg)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e-8])
def test_every_nonzero_or_nonfinite_difference_refuses(value):
    with pytest.raises(Refusal, match="exact-zero"):
        check_difference(torch.tensor([0, value], dtype=torch.float32, device="cpu"))


def test_missing_and_empty_measurements_are_not_passes():
    with pytest.raises(Refusal, match="rollout_logprobs"):
        require_comparison({}, None)
    with pytest.raises(Refusal, match="no trainable"):
        require_comparison(
            {
                "rollout_logprobs": torch.zeros(1, dtype=torch.float32, device="cpu"),
                "loss_mask": torch.zeros(1, dtype=torch.float32, device="cpu"),
            },
            object(),
        )


def test_real_framework_config_one_flag_preserves_training_choices(monkeypatch):
    # A source checkout can expose a namespace named skyrl without installing
    # its optional training package. Probe the module this test actually needs.
    SkyRLTrainConfig = pytest.importorskip("skyrl.train.config").SkyRLTrainConfig

    monkeypatch.setattr("isoexec.models.config_for", lambda path, **_kwargs: NS(layers=(), mtp=None))
    cfg = SkyRLTrainConfig()
    assert "enable_isoexec" in cfg.__dataclass_fields__
    assert "enable_isoexec" not in cfg.trainer.__dataclass_fields__
    cfg.trainer.strategy = "megatron"
    cfg.trainer.policy.model.path = "supported-checkpoint"
    cfg.enable_isoexec = True
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.policy.megatron_config.tensor_model_parallel_size = 4
    cfg.generator.inference_engine.tensor_parallel_size = 8
    cfg.generator.inference_engine.enforce_eager = True
    cfg.generator.inference_engine.enable_prefix_caching = False
    result = resolved(cfg)
    assert cfg.trainer.policy.megatron_config.tensor_model_parallel_size == 4
    assert result.engine_tp == 8 and result.cudagraph_mode == "NONE"


def test_real_framework_full_distribution_config_resolves_both_local_projects(monkeypatch):
    SkyRLTrainConfig = pytest.importorskip("skyrl.train.config").SkyRLTrainConfig

    monkeypatch.setattr("isoexec.models.config_for", lambda path, **_kwargs: NS(layers=(), mtp=None))
    cfg = SkyRLTrainConfig.from_cli_overrides(
        [
            "trainer.strategy=megatron",
            "enable_isoexec=true",
            "trainer.rollout_logprob_comparison=full",
            "trainer.remove_microbatch_padding=true",
            "trainer.policy.model.path=/local/model",
            "trainer.placement.policy_num_gpus_per_node=1",
            "generator.inference_engine.logprob_output=full",
            "generator.inference_engine.tensor_parallel_size=1",
            "generator.inference_engine.enable_prefix_caching=false",
            "generator.inference_engine.enforce_eager=true",
            "generator.batched=true",
            "generator.sampling_params.temperature=1.0",
            "generator.sampling_params.logprobs=1",
        ]
    )

    options = resolved(cfg)
    assert options.full_distribution_comparison is True
    assert options.engine_tp == 1
    assert options.cudagraph_mode == "NONE"


def test_channel_config_sets_original_group_bounds_without_global_pins(monkeypatch, tmp_path):
    pytest.importorskip("skyrl.train.config")
    pytest.importorskip("megatron.core")
    import os
    import yaml
    from pathlib import Path
    from isoexec.integrations.skyrl.megatron import channel_config
    from isoexec.ops.collectives import nccl_identity

    monkeypatch.setattr(nccl_identity, "_DECLARED_PLAN", None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    for name in ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
        monkeypatch.setenv(name, "1")
    mc = NS(tensor_model_parallel_size=2, expert_model_parallel_size=1,
            pipeline_model_parallel_size=1, context_parallel_size=1)
    path = channel_config(mc)
    assert path is not None
    assert yaml.safe_load(Path(path).read_text()) == {"tp": {"min_ctas": 1, "max_ctas": 8}}
    assert not {"NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"} & os.environ.keys()


def test_enabled_framework_never_skips_the_independent_policy_forward():
    pytest.importorskip("skyrl.train.trainer")
    from skyrl.train.trainer import RayPPOTrainer

    trainer = NS(cfg=NS(enable_isoexec=True, trainer=NS()))
    assert cast(Any, RayPPOTrainer)._skip_policy_forward(trainer, {}) is False


def test_engine_actor_environment_contains_resolved_defaults_without_global_nccl_pins(monkeypatch):
    import os
    from isoexec.integrations.skyrl.config import engine_runtime_env
    # Import the defaults before measuring resolution; Torch imports initialize
    # their own cache environment independently of this pure mapping operation.
    from isoexec.runtimes import trainer_installs as host

    assert host.TRAINER_ENV

    monkeypatch.delenv("ISOEXEC", raising=False)
    monkeypatch.setenv("ISOEXEC_FLA_SOURCE", "/pinned/fla")
    monkeypatch.setenv("ISOEXEC_MM_CUBLASLT", "1")
    monkeypatch.setenv("NCCL_ALGO", "allreduce:tree")
    monkeypatch.setenv("NCCL_MIN_NCHANNELS", "1")
    monkeypatch.setenv("NCCL_MAX_NCHANNELS", "1")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/pinned/cudnn/lib")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/mnt/local_store/inductor")
    monkeypatch.setenv("ISOEXEC_MM_CUBLASLT_CACHE", "/mnt/local_store/private-mm")
    before = dict(os.environ)
    env = engine_runtime_env(NS(model="model-path"))
    assert env["ISOEXEC"] == "1"
    assert env["ISOEXEC_PIK"] == "1"
    assert env["ISOEXEC_GDN"] == "1"
    assert env["ISOEXEC_FLA_SOURCE"] == "/pinned/fla"
    assert env["ISOEXEC_MODEL_PATH"] == "model-path"
    assert env["VLLM_PLUGINS"] == "isoexec"
    assert env["VLLM_BATCH_INVARIANT"] == "1"
    assert env["LD_LIBRARY_PATH"] == "/pinned/cudnn/lib"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/mnt/local_store/inductor"
    assert env["ISOEXEC_MM_CUBLASLT_CACHE"] == "/mnt/local_store/private-mm"
    assert not {"NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"} & env.keys()
    assert dict(os.environ) == before


def test_hybrid_prefix_capability_resolution_is_explicit(monkeypatch):
    from isoexec.schema.model import GDN

    gdn = GDN(num_key_heads=1, num_value_heads=1, key_head_dim=16, value_head_dim=16, conv_kernel=4)
    model = NS(layers=((gdn, None),), mtp=None)
    monkeypatch.setattr("isoexec.models.config_for", lambda path, **_kwargs: model)
    cfg = config()
    cfg.generator.inference_engine.enable_prefix_caching = True
    result = resolved(cfg)
    assert cfg.generator.inference_engine.enable_prefix_caching is True
    assert result.enable_prefix_caching is False
    report = cfg.trainer._isoexec_feature_resolution["generator.inference_engine.enable_prefix_caching"]
    assert report == {"requested": True, "resolved": False, "reason": "IsoExec GDN prefix reuse is unsupported"}


@pytest.mark.parametrize("colocated", [False, True])
def test_engine_expert_parallelism_resolves_only_across_the_engines_data_parallel_ranks(monkeypatch, colocated):
    """The blanket ``expert_parallel_size == 1`` pin refused the one shape the vLLM host can run (its own
    dispatch over the DP ranks) before the host was asked; found by the login-node config preflight."""
    monkeypatch.setattr("isoexec.models.config_for", lambda model, **_kwargs: NS(layers=(), mtp=None))
    cfg = config()
    cfg.trainer.placement = NS(colocate_all=colocated)
    engine = cfg.generator.inference_engine
    engine.tensor_parallel_size, engine.data_parallel_size, engine.expert_parallel_size = 1, 2, 2
    assert resolved(cfg).engine_ep == 2
    engine.tensor_parallel_size, engine.expert_parallel_size = 2, 4
    assert resolved(cfg).engine_ep == 4
    for tp, dp, ep in ((1, 1, 2), (1, 2, 4), (2, 2, 2)):
        engine.tensor_parallel_size, engine.data_parallel_size, engine.expert_parallel_size = tp, dp, ep
        with pytest.raises(ValueError, match="only across the engine's data-parallel ranks"):
            resolved(cfg)
    engine.tensor_parallel_size, engine.data_parallel_size, engine.expert_parallel_size = 1, 2, 0
    with pytest.raises(ValueError, match="positive integer"):
        resolved(cfg)
