"""Resolve the one-flag SkyRL integration from SkyRL's existing configuration."""

from isoexec.checks import dependencies
from isoexec.config import IsoExecConfig
from .model_folder import configuration_path, placement_policy, prepare_checkpoints, source_config


def preserve_weights_on_sleep(cfg):
    """MLA needs level-1 sleep to retain its absorbed projection state."""
    if not cfg.trainer.enable_isoexec:
        return False
    prepare_checkpoints(cfg.trainer)
    selected = source_config(cfg.trainer, cfg.trainer.policy.model.path)
    if selected is not None:
        from isoexec.runtimes.vllm.preinstance import preinstance_facts

        facts = preinstance_facts(*selected, max_tokens=4096)
        return any(ref.op_id == "attention.core.mla" for ref in facts.contract.state_refs)
    from isoexec.models import config_for
    from isoexec.schema import MLA

    model = config_for(cfg.trainer.policy.model.path)
    return any(isinstance(mixer, MLA) for mixer, _ in model.layers)


def resolve(cfg):
    trainer, engine = cfg.trainer, cfg.generator.inference_engine
    if not trainer.enable_isoexec:
        return None
    # Check dependency compatibility before workers start.
    rows = dependencies.check(host="skyrl")
    gap = dependencies.unverified(rows)
    if gap:
        print(
            f"[ISOEXEC-DEPENDENCIES] accepted but NOT gate-verified here: {', '.join(gap)}. "
            f"These are inside the declared range and IsoExec will run, but the test gate has not "
            f"been run against them; a bitwise claim is only as strong as where it was measured.",
            flush=True,
        )
    checks = {
        "trainer.strategy": (trainer.strategy, "megatron"),
        "generator.inference_engine.backend": (engine.backend, "vllm"),
        "trainer.bf16": (trainer.bf16, True),
        "trainer.remove_microbatch_padding": (trainer.remove_microbatch_padding, True),
        "trainer.policy.use_torch_compile": (trainer.policy.use_torch_compile, False),
        "trainer.policy.model.lora.rank": (trainer.policy.model.lora.rank, 0),
        "trainer.policy.model.fake_int4_qat.enabled": (trainer.policy.model.fake_int4_qat.enabled, False),
        "trainer.mtp.enabled": (trainer.mtp.enabled, False),
        "trainer.fused_lm_head_logprob": (trainer.fused_lm_head_logprob, False),
        "trainer.policy.megatron_config.moe_enable_routing_replay": (
            trainer.policy.megatron_config.moe_enable_routing_replay,
            False,
        ),
        "trainer.policy.megatron_config.freeze_moe_router": (trainer.policy.megatron_config.freeze_moe_router, False),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(f"trainer.enable_isoexec=true requires {name}={expected!r}, got {actual!r}")
    full_distribution = getattr(trainer, "rollout_logprob_comparison", "action") == "full"
    if full_distribution and not trainer.recompute_old_logprobs_per_minibatch:
        raise ValueError(
            "trainer.enable_isoexec=true with full comparison requires "
            "trainer.recompute_old_logprobs_per_minibatch=true so the driver's exact call plan matches native prescore"
        )
    # IsoExec owns engine expert dispatch across DP and TP groups.
    engine_ep = engine.expert_parallel_size
    if not isinstance(engine_ep, int) or isinstance(engine_ep, bool) or engine_ep < 1:
        raise ValueError(f"generator.inference_engine.expert_parallel_size must be a positive integer, got {engine_ep!r}")
    if engine_ep != 1 and (
        engine.data_parallel_size <= 1 or engine_ep != engine.data_parallel_size * engine.tensor_parallel_size
    ):
        raise ValueError(
            "trainer.enable_isoexec=true hosts engine expert parallelism only across the engine's data-parallel "
            f"ranks: generator.inference_engine.expert_parallel_size must be 1 or data_parallel_size x "
            f"tensor_parallel_size with data_parallel_size > 1, got expert_parallel_size={engine_ep}, "
            f"data_parallel_size={engine.data_parallel_size}, tensor_parallel_size={engine.tensor_parallel_size}"
        )
    engine_pp = engine.pipeline_parallel_size
    if not isinstance(engine_pp, int) or isinstance(engine_pp, bool) or engine_pp < 1:
        raise ValueError(
            f"generator.inference_engine.pipeline_parallel_size must be a positive integer, got {engine_pp!r}"
        )
    cp = trainer.policy.megatron_config.context_parallel_size
    if cp not in (1, 2) or isinstance(cp, bool):
        raise ValueError(
            f"trainer.enable_isoexec=true requires trainer.policy.megatron_config.context_parallel_size in (1, 2), got {cp!r}"
        )
    pp = trainer.policy.megatron_config.pipeline_model_parallel_size
    if not isinstance(pp, int) or isinstance(pp, bool) or pp < 1:
        raise ValueError(
            f"trainer.policy.megatron_config.pipeline_model_parallel_size must be a positive integer, got {pp!r}"
        )
    if engine.fp8_weight_sync_mode is not None:
        raise ValueError("trainer.enable_isoexec=true does not support generator.inference_engine.fp8_weight_sync_mode")
    if engine.weight_sync_backend not in ("auto", "cuda_ipc", "nccl", "broadcast"):
        raise ValueError(
            f"trainer.enable_isoexec=true does not support generator.inference_engine.weight_sync_backend={engine.weight_sync_backend!r}"
        )
    if engine.model_dtype not in ("auto", "bfloat16", "bf16"):
        raise ValueError("generator.inference_engine.model_dtype must be bfloat16 for IsoExec")
    if engine.engine_init_kwargs.get("logprobs_mode", "raw_logprobs") != "raw_logprobs":
        raise ValueError("generator.inference_engine.engine_init_kwargs.logprobs_mode must be raw_logprobs for IsoExec")
    prepare_checkpoints(trainer)
    selected = source_config(trainer, trainer.policy.model.path)
    trainer_capture_max_tokens = 0
    if selected is not None:
        from .trainer_profile import v2_trainer_capture_bound

        trainer_capture_max_tokens = v2_trainer_capture_bound(cfg)
    if selected is None:
        from isoexec.models import config_for
        from isoexec.runtimes.vllm.registration import capabilities_for_config

        from .model_folder import execution_profile
        hybrid = capabilities_for_config(config_for(trainer.policy.model.path,
                    execution_profile=execution_profile(trainer, trainer.policy.model.path))).is_hybrid
    else:
        from isoexec.runtimes.vllm.preinstance import preinstance_facts

        hybrid = preinstance_facts(*selected, max_tokens=int(engine.max_num_batched_tokens or 4096)).has_gdn
    prefix_caching = engine.enable_prefix_caching
    feature_resolution = {}
    if prefix_caching:
        if hybrid:
            from loguru import logger

            prefix_caching = False
            feature_resolution["generator.inference_engine.enable_prefix_caching"] = {
                "requested": True,
                "resolved": False,
                "reason": "IsoExec GDN prefix reuse is unsupported",
            }
            logger.info("IsoExec capability resolution: {}", feature_resolution)
    trainer._isoexec_feature_resolution = feature_resolution
    overrides = engine.engine_init_kwargs
    compilation = overrides.get("compilation_config", {})
    if not isinstance(compilation, dict):
        raise ValueError(
            "generator.inference_engine.engine_init_kwargs.compilation_config must be a mapping for IsoExec"
        )
    if compilation.get("mode", 0) not in (0, "NONE"):
        raise ValueError(
            "IsoExec requires generator.inference_engine.engine_init_kwargs.compilation_config.mode=0; CUDA graphs remain supported"
        )
    mode = compilation.get("cudagraph_mode", "NONE" if engine.enforce_eager else "FULL_DECODE_ONLY")
    passes = compilation.get("pass_config") or {}
    if not isinstance(passes, dict):
        raise ValueError("generator.inference_engine.engine_init_kwargs.compilation_config.pass_config must be a mapping")
    engine_sp = passes.get("enable_sp", False)
    if not isinstance(engine_sp, bool):
        raise ValueError("generator.inference_engine.engine_init_kwargs.compilation_config.pass_config.enable_sp must be a bool")
    if selected is None and engine_sp and engine.num_engines != 1:
        raise ValueError("engine SP initially requires generator.inference_engine.num_engines=1")
    options = IsoExecConfig(
        scoring="contracted",
        score_temperature=(
            trainer.algorithm.temperature
            if trainer.algorithm.temperature is not None
            else cfg.generator.sampling_params.temperature
        ),
        logprob_bound=0.0,
        logprob_gate_interval=1,
        full_distribution_comparison=full_distribution,
        engine_tp=engine.tensor_parallel_size,
        engine_ep=engine.expert_parallel_size,
        engine_sp=engine_sp,
        enable_prefix_caching=prefix_caching,
        enable_chunked_prefill=overrides.get("enable_chunked_prefill", engine.enable_chunked_prefill),
        cudagraph_mode=mode,
        max_model_len=overrides.get("max_model_len", 0),
        max_num_batched_tokens=engine.max_num_batched_tokens or 0,
        trainer_capture_max_tokens=trainer_capture_max_tokens,
        tokenizer_path=configuration_path(trainer.policy.model.path) if selected is not None else None,
    )
    trainer._isoexec_config = options
    if selected is not None:
        from .aux_batch import install_padding_tracking
        from .aux_worker import install_policy_worker

        install_padding_tracking()
        install_policy_worker()
    return options


def engine_args(cfg, args):
    """Register the model after normal SkyRL option resolution, preserving transport."""
    from isoexec import api
    from isoexec.runtimes.trainer_installs import apply_trainer_env
    from isoexec.runtimes.vllm.vllm_patches import apply_vllm_isoexec_env, neutralize_vllm_nccl_channel_pin
    import os

    original_checkpoint = cfg.trainer.policy.model.path
    options = resolve(cfg)
    if options is None:
        return
    apply_trainer_env(args.model)
    os.environ["VLLM_PLUGINS"] = "isoexec"
    if int(getattr(args, "data_parallel_size", 1) or 1) > 1:
        # Dense-only engine data parallelism: each replica is a full IsoExec host producing its own
        # rows. The wrapper still refuses MoE under DP; this only declares the deployment's intent.
        os.environ["ISOEXEC_ENGINE_DENSE_DP"] = "1"
    apply_vllm_isoexec_env()
    neutralize_vllm_nccl_channel_pin()
    selected = source_config(cfg.trainer, cfg.trainer.policy.model.path)
    if selected is None:
        from dataclasses import asdict
        from isoexec.models import config_for
        from .model_folder import execution_profile
        profile = execution_profile(cfg.trainer, args.model)
        additional = dict(getattr(args, "additional_config", None) or {})
        settings = dict(additional.get("isoexec") or {})
        if profile is not None:
            settings["execution_profile"] = asdict(profile)
        additional["isoexec"] = settings
        args.additional_config = additional
        changes = api.register("vllm", model=args.model, cfg=config_for(args.model, execution_profile=profile),
                               engine_kwargs=vars(args), isoexec_config=options)
    else:
        source, raw = selected
        checkpoint = cfg.trainer.policy.model.path
        artifact = getattr(cfg.trainer, "_isoexec_checkpoint_artifacts", {}).get("policy")
        origin = artifact["repo_id"] if artifact is not None else original_checkpoint
        if args.model not in (original_checkpoint, checkpoint, origin, configuration_path(checkpoint)):
            raise ValueError("V2 engine model must use the resolved policy checkpoint artifact")
        args.model = configuration_path(checkpoint)
        tokenizer = getattr(args, "tokenizer", None)
        if tokenizer not in (None, original_checkpoint, checkpoint, origin, configuration_path(checkpoint)):
            raise ValueError("V2 tokenizer must use the same resolved policy artifact")
        args.tokenizer = configuration_path(checkpoint)
        if artifact is not None:
            args.revision = args.tokenizer_revision = args.code_revision = artifact["revision"]
        policy = {"leaves": 8, "leaf_dtype": "bf16", **placement_policy(cfg.trainer, "inference")}
        additional = dict(getattr(args, "additional_config", None) or {})
        settings = dict(additional.get("isoexec") or {})
        settings.update(placement_policy=policy, engine_ep=options.engine_ep)
        if artifact is not None:
            settings["checkpoint_artifact"] = artifact
        else:
            settings.pop("checkpoint_artifact", None)
        additional["isoexec"] = settings
        args.additional_config = additional
        changes = api.register("vllm", model=source, raw_config=raw, checkpoint=checkpoint,
                               engine_kwargs=vars(args), score_temperature=options.score_temperature,
                               enable_prefix_caching=options.enable_prefix_caching,
                               enable_chunked_prefill=options.enable_chunked_prefill,
                               cudagraph_mode=options.cudagraph_mode, engine_sp=options.engine_sp)
    for name, value in changes.items():
        setattr(args, name, value)
    args.additional_config["isoexec"]["capability_resolution"] = cfg.trainer._isoexec_feature_resolution
    # Both hosts derive the model folder from the same checkpoint.


def engine_runtime_env(args):
    """Carry resolved kernel defaults into a fresh Ray engine actor before imports."""
    from isoexec.runtimes.environment import resolved_environment

    return resolved_environment(args.model)
