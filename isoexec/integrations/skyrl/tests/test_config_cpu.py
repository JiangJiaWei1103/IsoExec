import json
from types import SimpleNamespace as NS
from typing import Any, cast
import pytest
from safetensors.torch import save_file
import torch
from isoexec.checks import Refusal
from isoexec.integrations.skyrl.audit import require_comparison, check_difference
from isoexec.integrations.skyrl.config import resolve

SOURCE = {"api_version": 2, "package": "isoexec.models.v2.qwen3_5"}


@pytest.fixture(autouse=True)
def native_driver(monkeypatch):
    # Native dependency admission runs inside the GPU image; policy actor and padding selection are
    # covered by test_aux_worker_cpu and test_aux_batch_cpu.
    monkeypatch.setattr("isoexec.integrations.skyrl.config.dependencies.check", lambda **_kwargs: [])
    monkeypatch.setattr("isoexec.integrations.skyrl.aux_batch.install_padding_tracking", lambda: None)
    monkeypatch.setattr("isoexec.integrations.skyrl.aux_worker.install_policy_worker", lambda: None)


@pytest.fixture
def checkpoint(tmp_path):
    """A local artifact the driver resolves: config.json beside one safetensors file."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    save_file({"probe": torch.tensor([1.0])}, str(tmp_path / "model.safetensors"))
    return str(tmp_path)


def resolved(cfg):
    result = resolve(cfg)
    assert result is not None, "These cases explicitly enable the integration"
    return result


def config(checkpoint=None):
    """SkyRL options for :func:`resolve`; ``checkpoint`` selects a resolvable native source."""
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
    cfg = NS(enable_isoexec=True, isoexec_model=None, trainer=trainer,
             generator=NS(inference_engine=engine, sampling_params=NS(temperature=1.0)))
    if checkpoint is not None:
        cfg.isoexec_model = {"source": dict(SOURCE)}
        policy.model.path = checkpoint
        trainer.ckpt_interval = trainer.hf_save_interval = -1
        trainer.resume_mode = "none"
        trainer.isoexec_capture_max_tokens = 4096
    return cfg


def test_configuration_preserves_parallel_and_capture(checkpoint):
    cfg = config(checkpoint)
    result = resolved(cfg)
    assert result.engine_tp == 4 and result.cudagraph_mode == "FULL_DECODE_ONLY"
    assert result.logprob_bound == 0 and result.trainer_capture_max_tokens == 4096
    cfg.generator.inference_engine.enforce_eager = True
    assert resolved(cfg).cudagraph_mode == "NONE"


def test_trainer_pipeline_parallelism_is_left_to_the_mesh_validator(checkpoint):
    """PP>1 resolves here (the mesh and the Megatron host own its admission); nonsense still refuses,
    and the dimensions this level DOES pin keep refusing."""
    cfg = config(checkpoint)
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


def test_full_distribution_mode_is_forwarded_to_isoexec(checkpoint):
    cfg = config(checkpoint)
    cfg.trainer.rollout_logprob_comparison = "full"

    assert resolved(cfg).full_distribution_comparison is True


def test_full_distribution_requires_native_minibatch_recompute(checkpoint):
    cfg = config(checkpoint)
    cfg.trainer.rollout_logprob_comparison = "full"
    cfg.trainer.recompute_old_logprobs_per_minibatch = False

    with pytest.raises(ValueError, match="recompute_old_logprobs_per_minibatch=true"):
        resolved(cfg)

    cfg.trainer.rollout_logprob_comparison = "action"
    assert resolved(cfg).full_distribution_comparison is False


def test_unsupported_backend_and_missing_native_source_fail_before_build(checkpoint):
    cfg = config(checkpoint)
    cfg.trainer.strategy = "fsdp"
    with pytest.raises(ValueError, match="trainer.strategy"):
        resolved(cfg)
    cfg.trainer.strategy = "megatron"
    cfg.isoexec_model = None
    with pytest.raises(ValueError, match="requires isoexec_model.source"):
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


def test_real_framework_config_one_flag_preserves_training_choices(checkpoint):
    # A source checkout can expose a namespace named skyrl without installing
    # its optional training package. Probe the module this test actually needs.
    SkyRLTrainConfig = pytest.importorskip("skyrl.train.config").SkyRLTrainConfig

    cfg = SkyRLTrainConfig()
    assert "enable_isoexec" in cfg.__dataclass_fields__
    assert "enable_isoexec" not in cfg.trainer.__dataclass_fields__
    cfg.trainer.strategy = "megatron"
    cfg.trainer.policy.model.path = checkpoint
    cfg.isoexec_model = {"source": dict(SOURCE)}
    cfg.trainer.ckpt_interval = -1
    cfg.trainer.resume_mode = "none"
    cfg.trainer.isoexec_capture_max_tokens = 4096
    cfg.enable_isoexec = True
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.policy.megatron_config.tensor_model_parallel_size = 4
    cfg.generator.inference_engine.tensor_parallel_size = 8
    cfg.generator.inference_engine.enforce_eager = True
    cfg.generator.inference_engine.enable_prefix_caching = False
    result = resolved(cfg)
    assert cfg.trainer.policy.megatron_config.tensor_model_parallel_size == 4
    assert result.engine_tp == 8 and result.cudagraph_mode == "NONE"


def test_real_framework_full_distribution_config_resolves_both_local_projects(checkpoint):
    SkyRLTrainConfig = pytest.importorskip("skyrl.train.config").SkyRLTrainConfig

    cfg = SkyRLTrainConfig.from_cli_overrides(
        [
            "trainer.strategy=megatron",
            "enable_isoexec=true",
            f"isoexec_model.source.api_version={SOURCE['api_version']}",
            f"isoexec_model.source.package={SOURCE['package']}",
            "trainer.ckpt_interval=-1",
            "trainer.resume_mode=none",
            "trainer.isoexec_capture_max_tokens=4096",
            "trainer.rollout_logprob_comparison=full",
            "trainer.remove_microbatch_padding=true",
            f"trainer.policy.model.path={checkpoint}",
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


@pytest.mark.parametrize("colocated", [False, True])
def test_engine_expert_parallelism_resolves_only_across_the_engines_data_parallel_ranks(checkpoint, colocated):
    """The blanket ``expert_parallel_size == 1`` pin refused the one shape the vLLM host can run (its own
    dispatch over the DP ranks) before the host was asked; found by the login-node config preflight."""
    cfg = config(checkpoint)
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
