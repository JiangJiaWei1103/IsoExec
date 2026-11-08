"""Register the IsoExec model with vLLM and install the engine stack in each vLLM process."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isoexec.compiler.source import ModelSource

#: Architecture names ``register_native`` writes into ``hf_overrides``. Graphs with GDN state layers
#: take vLLM's hybrid cache configuration; graphs without them must not.
NATIVE_ARCH = "VllmModel"
NATIVE_DENSE_ARCH = "DenseVllmModel"


def register_native_model_class() -> None:
    """Register the native constructors and hybrid configuration without building a model."""
    registry = import_module("vllm.model_executor.models.registry").ModelRegistry
    registry.register_model(NATIVE_ARCH, "isoexec.runtimes.vllm.factory:VllmModel")
    registry.register_model(NATIVE_DENSE_ARCH, "isoexec.runtimes.vllm.factory:DenseVllmModel")
    configs = import_module("vllm.model_executor.models.config")
    configs.MODELS_CONFIG_MAP.setdefault(NATIVE_ARCH, configs.HybridAttentionMambaModelConfig)


def register_native(source: ModelSource, raw_config: Mapping[str, Any], *, checkpoint: str,
                    engine_kwargs: Mapping[str, Any] | None = None,
                    score_temperature: float = 1.0, cudagraph_mode: str = "NONE") -> dict[str, Any]:
    """Return native LLM kwargs for the BF16 model.

    ``raw_config`` is the original HF config.json before architecture overrides.
    Source configuration stays in native additional_config for worker-side
    construction. The ordinary vLLM loader owns checkpoint iteration and loading.
    An exact file supplies its directory for model configuration and its filename
    as the native loader's weight pattern. ``cudagraph_mode`` is NONE or
    FULL_DECODE_ONLY; graphs are captured without compilation. Models with GDN
    layers select the hybrid native class; others select the dense class.
    """
    from pathlib import Path

    import isoexec.nn
    from isoexec.compiler.weights import local_checkpoint_path

    if cudagraph_mode not in ("NONE", "FULL_DECODE_ONLY"):
        raise ValueError(f"cudagraph_mode={cudagraph_mode!r}: expected NONE or FULL_DECODE_ONLY")
    kwargs = dict(engine_kwargs or {})
    additional = dict(kwargs.get("additional_config") or {})
    settings = dict(additional.get("isoexec") or {})
    settings.update(model_source=source.to_dict(), raw_model_config=dict(raw_config),
                    score_temperature=score_temperature)
    path = Path(checkpoint).expanduser()
    settings.pop("checkpoint_path", None)
    if path.is_file():
        path = local_checkpoint_path(path)
        settings["checkpoint_path"] = str(path)
        kwargs["served_model_name"] = kwargs.get("served_model_name") or [str(path)]
        checkpoint = str(path.parent)
    additional["isoexec"] = settings
    overrides = dict(kwargs.get("hf_overrides") or {})
    hybrid = any(isinstance(module, isoexec.nn.GDN) for module in source.build_meta(raw_config).modules())
    overrides["architectures"] = [NATIVE_ARCH if hybrid else NATIVE_DENSE_ARCH]
    compilation = compilation_config_values(kwargs.get("compilation_config"))
    compilation["mode"] = 0  # CompilationMode.none
    compilation["cudagraph_mode"] = cudagraph_mode
    # pik collectives need one eager pass per shape before capture freezes them.
    compilation["cudagraph_num_of_warmups"] = max(1, compilation.get("cudagraph_num_of_warmups", 0))
    if cudagraph_mode != "NONE" and int(kwargs.get("max_num_seqs") or 0) > 512:
        compilation.setdefault("max_cudagraph_capture_size", kwargs["max_num_seqs"])
    kwargs.update(model=checkpoint, additional_config=additional, hf_overrides=overrides,
                  load_format="auto", dtype="bfloat16", enforce_eager=cudagraph_mode == "NONE",
                  compilation_config=compilation,
                  attention_backend="CUSTOM", logprobs_mode="raw_logprobs",
                  disable_cascade_attn=True, enable_prefix_caching=False,
                  enable_chunked_prefill=False, mamba_ssm_cache_dtype="float32")
    register_plugin()
    return kwargs


def _drop_unset(config):
    """Recursively omit dataclass fields whose value is their None default. CLI JSON round trips
    otherwise turn absent optional booleans into explicit null values that vLLM rejects.
    """
    out = {}
    for field in fields(config):
        if not field.init:
            continue
        value = getattr(config, field.name)
        if field.default is None and value is None:
            continue
        if is_dataclass(value) and not isinstance(value, type):
            value = _drop_unset(value)
        out[field.name] = value
    return out


def compilation_config_values(config):
    """Preserve the native CLI's dataclass or JSON configuration as plain kwargs."""
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError as error:
            raise ValueError("compilation_config: expected a JSON object") from error
    if config is None:
        config = {}
    if is_dataclass(config) and not isinstance(config, type):
        config = _drop_unset(config)
    if not isinstance(config, Mapping):
        raise ValueError("compilation_config: expected a mapping, dataclass, or JSON object")
    return dict(config)


_PLUGIN_INSTALLED = False


def register_plugin() -> None:
    """Register the native model classes, attention backend and vLLM hooks in this process.

    Runs where ``register_native`` builds the kwargs and, through the general plugin, in every vLLM
    process (API server, engine core, each worker): vLLM's model registry and the patched classes
    are per process, and spawned processes resolve ``hf_overrides.architectures`` against their own
    registry. Importing this module must not initialize CUDA.
    """
    global _PLUGIN_INSTALLED
    # vLLM forwards its VLLM_* environment namespace to the processes it spawns, so the plugin in
    # each of them knows this job opted in.
    os.environ["VLLM_ISOEXEC_REGISTERED"] = "1"
    if _PLUGIN_INSTALLED:
        return
    register_native_model_class()
    from isoexec.ops.attention import (
        varlen_backend,  # noqa: F401  -- @register_backend(CUSTOM)
    )
    from isoexec.runtimes.vllm.vllm_patches import (
        patch_vllm_cumem_sleep,
        patch_vllm_full_vocabulary_logprobs,
        patch_vllm_kernel_warmup,
        patch_vllm_sampler_logprobs_rowinv,
        patch_vllm_sampler_temperature,
        patch_vllm_shm_dequeue,
    )

    patch_vllm_sampler_logprobs_rowinv()
    # LogprobsProcessor lives in the API server and holds each logprobs=-1 row until the
    # response finishes, so this hook has to be installed there, not only in the workers.
    patch_vllm_full_vocabulary_logprobs()
    patch_vllm_sampler_temperature()
    # In every worker process, before any engine sleeps: see the patch for the vLLM 0.28 double unmap.
    patch_vllm_cumem_sleep()
    # The engine core reads worker responses, whose logprob rows must not alias a reusable ring slot.
    patch_vllm_shm_dequeue()
    # IsoExec models own their kernels: vLLM's SM100 CuTe-DSL router warmup has nothing to build.
    patch_vllm_kernel_warmup()

    # vLLM caches the GDN backend's batch-invariance answer; lift the veto before anything asks.
    # GDN core binding lifts it again, idempotently.
    if os.environ.get("ISOEXEC_GDN") == "1":
        from isoexec.runtimes.vllm.gdn_engine_patch import lift_gdn_batch_invariance_veto

        lift_gdn_batch_invariance_veto()

    # Publish readiness only after every installer succeeds; failed attempts retry.
    _PLUGIN_INSTALLED = True
    print("[ISOEXEC-PLUGIN] native model registered (CUSTOM varlen backend, sampler pins)", flush=True)


__all__ = [
    "NATIVE_ARCH",
    "NATIVE_DENSE_ARCH",
    "compilation_config_values",
    "register_native",
    "register_native_model_class",
    "register_plugin",
]
