"""Translate the selected rollout configuration into the registered IsoExec host."""
import os
import logging
from isoexec import api

from .config import IntegrationError, validate_model


def configure(host, model_config, rollout_config, args):
    cfg = validate_model(model_config)
    if rollout_config.quantization is not None:
        raise IntegrationError("rollout.quantization: IsoExec supports the checkpoint's bf16 weights")
    if rollout_config.checkpoint_engine.backend in ("delta_sharded", "delta"):
        raise IntegrationError("rollout.checkpoint_engine.backend: IsoExec requires full named-tensor updates")
    if rollout_config.data_parallel_size != 1:
        raise IntegrationError("rollout.data_parallel_size: IsoExec rollout requires DP1 per replica")
    if host == "vllm":
        os.environ["VLLM_PLUGINS"] = "isoexec"
        from isoexec.config import IsoExecConfig
        settings = IsoExecConfig(
            score_temperature=model_config.isoexec_score_temperature,
            # GDN cache state is anchored at CPR chunk boundaries; vLLM's
            # prefix reuse cannot resume that state. Attention-only models
            # retain the caller's native cache setting.
            enable_prefix_caching=rollout_config.enable_prefix_caching
            and not any(mixer.kind == "gdn" for mixer, _ in cfg.layers),
            enable_chunked_prefill=rollout_config.enable_chunked_prefill,
            cudagraph_mode="NONE" if rollout_config.enforce_eager else "FULL_DECODE_ONLY",
        )
        args = api.register(host, model=model_config.local_path, engine_kwargs=args, isoexec_config=settings)
        logging.getLogger(__name__).info(
            "IsoExec vLLM resolved cache posture: enable_prefix_caching=%s, enable_chunked_prefill=%s",
            args["enable_prefix_caching"], args["enable_chunked_prefill"],
        )
        args["worker_extension_cls"] = "isoexec.integrations.verl.vllm.VerifiedWeightWorker"
        return args
    if host == "sglang":
        from isoexec.runtimes.sglang.weights import STREAMING_FULL_LOADER_PATH
        args["disable_radix_cache"] = not rollout_config.enable_prefix_caching
        args["chunked_prefill_size"] = rollout_config.max_num_batched_tokens if rollout_config.enable_chunked_prefill else -1
        from isoexec.schema import PlacementSpec, RunConfig
        from isoexec.runtimes.sglang.install import PROFILE_VARIANT, HOST, PIK_LEAVES_DEFAULT
        tp = rollout_config.tensor_model_parallel_size
        run_config = RunConfig(
            profile_variant=PROFILE_VARIANT, precision_variant="bf16_cublaslt", host=HOST,
            placement=PlacementSpec(tp=tp, ep=1, etp=tp, dp=1, side="engine", leaves=PIK_LEAVES_DEFAULT),
            backward_tier="none", capture_regime="none" if rollout_config.enforce_eager else "full",
            score_temperature=model_config.isoexec_score_temperature,
        )
        args = api.register(host, model=model_config.local_path, engine_kwargs=args, run_config=run_config)
        logging.getLogger(__name__).info(
            "IsoExec SGLang resolved cache posture: disable_radix_cache=%s, chunked_prefill_size=%s",
            args["disable_radix_cache"], args["chunked_prefill_size"],
        )
        loaders = list(args.get("custom_weight_loader") or [])
        if STREAMING_FULL_LOADER_PATH not in loaders:
            loaders.append(STREAMING_FULL_LOADER_PATH)
        args["custom_weight_loader"] = loaders
        return args
    raise IntegrationError(f"rollout.name={host!r}: IsoExec supports vllm and sglang")
