"""vLLM registration of the unified-model host."""

from __future__ import annotations

import json
import logging
import os
from importlib import import_module
from typing import TYPE_CHECKING, Any
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass

from isoexec.schema import GDN, ModelConfig, decoder_rows
from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.vllm.loader import LOAD_FORMAT

if TYPE_CHECKING:
    from isoexec.model.v2.source import ModelSource

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelCapabilities:
    """The protocol answers vLLM reads off the class."""

    is_hybrid: bool
    supports_mrope: bool = True


#: Map model capabilities to registered wrapper classes.
_CLASS_BY_CAPS = {
    ModelCapabilities(is_hybrid=True, supports_mrope=True): (
        "IsoExecUnifiedModelHybridForCausalLM",
        "UnifiedModelVLLMHybridWrapper",
    ),
    ModelCapabilities(is_hybrid=False, supports_mrope=True): (
        "IsoExecUnifiedModelForCausalLM",
        "UnifiedModelVLLMWrapper",
    ),
}


# Optional additional_config model-folder override; raw checkpoint routing is authoritative.
COMPONENT_MODEL_KEY = "component_model"
NATIVE_ARCH = "VllmModel"
# Graphs without GDN state layers must not take vLLM's hybrid cache configuration.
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
    from isoexec.model.v2.weights import local_checkpoint_path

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


def execution_profile(vllm_config):
    """Read an explicit generic model execution profile from native options."""
    from isoexec.models.execution_profile import ExecutionProfile
    settings = (getattr(vllm_config, "additional_config", None) or {}).get("isoexec") or {}
    value = settings.get("execution_profile")
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"text_only", "mtp"}:
        raise ValueError("additional_config.isoexec.execution_profile requires text_only and mtp")
    return ExecutionProfile(text_only=value["text_only"], mtp=value["mtp"])


def component_model_folder(vllm_config, model_path: str) -> str:
    """Route raw checkpoint architecture to the canonical model folder. An additional_config folder
    override is accepted only when it agrees.
    """
    from isoexec.models import component_folder_for
    from isoexec.runtimes.vllm.wrapper import read_hf_config_dict

    routed = component_folder_for(read_hf_config_dict(model_path))
    settings = (getattr(vllm_config, "additional_config", None) or {}).get("isoexec") or {}
    named = settings.get(COMPONENT_MODEL_KEY)
    if named is None:
        return routed
    if not isinstance(named, str) or not named:
        raise BindingError(
            f"additional_config.isoexec.{COMPONENT_MODEL_KEY} names the model folder the component "
            f"tier builds from (an importable module path), got {named!r}"
        )
    if named != routed:
        raise BindingError(
            f"additional_config.isoexec.{COMPONENT_MODEL_KEY}={named!r} builds this engine out of a "
            f"different model folder than the one this checkpoint routes to ({routed!r}), which is "
            f"two models in one run. Leave the key unset: the folder is read off the checkpoint."
        )
    return routed


def capabilities_for_config(cfg: ModelConfig) -> ModelCapabilities:
    """Derived from the canonical config's records -- the only place architecture becomes protocol."""
    hybrid = any(isinstance(m, GDN) for m, _ in decoder_rows(cfg))
    return ModelCapabilities(is_hybrid=hybrid, supports_mrope=True)


def arch_name_for(caps: ModelCapabilities) -> str:
    try:
        return _CLASS_BY_CAPS[caps][0]
    except KeyError:
        raise ValueError(f"no unified-model wrapper class ships for capabilities {caps}") from None


def wrapper_class_for(caps: ModelCapabilities) -> type:
    """Return the wrapper class for the requested model capabilities."""
    from isoexec.runtimes.vllm import wrapper

    return getattr(wrapper, _CLASS_BY_CAPS[caps][1])


def _hf_overrides_for(caps: ModelCapabilities, existing: dict | None = None) -> dict:
    out = dict(existing or {})
    out["architectures"] = [arch_name_for(caps)]
    return out


def _register_model_to_vllm() -> tuple[str, ...]:
    """Register supported wrapper classes and vLLM's hybrid attention/Mamba configuration."""
    registry: Any = import_module("vllm.model_executor.models.registry")
    ModelRegistry = registry.ModelRegistry

    names = []
    for caps, (name, _attr) in _CLASS_BY_CAPS.items():
        ModelRegistry.register_model(name, wrapper_class_for(caps))
        names.append(name)
        if caps.is_hybrid:
            configs: Any = import_module("vllm.model_executor.models.config")
            configs.MODELS_CONFIG_MAP.setdefault(name, configs.HybridAttentionMambaModelConfig)
    logger.info("[isoexec-vllm] registered %s into vLLM ModelRegistry (class objects)", names)
    return tuple(names)


#: Use full decode graphs without compilation changing the bound numerical operations.
DEFAULT_CUDAGRAPH_MODE = "FULL_DECODE_ONLY"

#: vLLM's own ssm-state dtype for a hybrid model under batch invariance. ``"auto"`` would follow the
#: model dtype to bf16.
MAMBA_SSM_CACHE_DTYPE = "float32"

#: Select the hybrid prefix-cache layout for scheduler-step and block-boundary state.
MAMBA_CACHE_MODE_WITH_PREFIX_CACHING = "align"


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


def _engine_kwargs_for_model(
    kwargs: dict,
    cfg: ModelConfig,
    *,
    enable_prefix_caching: bool = False,
    enable_chunked_prefill: bool = False,
    cudagraph_mode: str = DEFAULT_CUDAGRAPH_MODE,
) -> dict:
    """Mutate/return vLLM `LLM` kwargs for the unified-model host."""
    if cudagraph_mode not in ("NONE", "FULL", "FULL_DECODE_ONLY"):
        raise ValueError(f"cudagraph_mode={cudagraph_mode!r}: expected NONE, FULL, or FULL_DECODE_ONLY")
    caps = capabilities_for_config(cfg)
    kwargs["enforce_eager"] = cudagraph_mode == "NONE"
    kwargs["hf_overrides"] = _hf_overrides_for(caps, kwargs.get("hf_overrides"))
    kwargs["attention_backend"] = "CUSTOM"
    kwargs["load_format"] = LOAD_FORMAT
    kwargs["logprobs_mode"] = "raw_logprobs"
    kwargs["enable_prefix_caching"] = bool(enable_prefix_caching)
    kwargs["enable_chunked_prefill"] = bool(enable_chunked_prefill)
    compilation = compilation_config_values(kwargs.get("compilation_config"))
    compilation["mode"] = 0  # CompilationMode.none
    compilation["cudagraph_mode"] = cudagraph_mode
    # Admission probes must execute before capture freezes the selected kernel.
    compilation["cudagraph_num_of_warmups"] = max(1, compilation.get("cudagraph_num_of_warmups", 0))
    if cudagraph_mode != "NONE" and int(kwargs.get("max_num_seqs") or 0) > 512:
        compilation.setdefault("max_cudagraph_capture_size", kwargs["max_num_seqs"])
    kwargs["compilation_config"] = compilation
    if caps.is_hybrid:
        kwargs["mamba_ssm_cache_dtype"] = MAMBA_SSM_CACHE_DTYPE
        if enable_prefix_caching:
            kwargs["mamba_cache_mode"] = MAMBA_CACHE_MODE_WITH_PREFIX_CACHING
    return kwargs


_PLUGIN_INSTALLED = False


def register_plugin() -> None:
    """Register the model, attention backend, and sampler hooks in each vLLM process."""
    global _PLUGIN_INSTALLED
    # Explicit API registration must survive spawned worker processes. vLLM
    # forwards its VLLM_* environment namespace to remote workers as well.
    os.environ['VLLM_ISOEXEC_REGISTERED'] = '1'
    if _PLUGIN_INSTALLED:
        return
    # Defer compatibility imports until worker device setup; plugin import must not initialize CUDA.
    _register_model_to_vllm()
    from isoexec.runtimes.vllm.v2 import register_v2_classes

    register_v2_classes()
    register_native_model_class()
    # The `isoexec` load format: `get_model_loader` resolves it worker-side, so the registration has
    # to exist in the worker, not only where the kwargs were built.
    from isoexec.runtimes.vllm.loader import install_loader

    install_loader()
    from isoexec.ops.attention import (
        varlen_backend,  # noqa: F401  -- @register_backend(CUSTOM)
    )
    from isoexec.runtimes.vllm.vllm_patches import (
        patch_vllm_cumem_sleep,
        patch_vllm_full_vocabulary_logprobs,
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

    # IsoExec supplies the deterministic GDN core required by batch-invariant execution.
    if os.environ.get("ISOEXEC_GDN") == "1":
        from isoexec.runtimes.vllm.gdn_engine_patch import lift_gdn_batch_invariance_veto

        lift_gdn_batch_invariance_veto()

    # Publish readiness only after every installer succeeds; failed attempts retry.
    _PLUGIN_INSTALLED = True
    print("[ISOEXEC-PLUGIN] unified-model host registered (CUSTOM varlen backend, sampler pins)", flush=True)


__all__ = [
    "COMPONENT_MODEL_KEY",
    "LOAD_FORMAT",
    "DEFAULT_CUDAGRAPH_MODE",
    "MAMBA_SSM_CACHE_DTYPE",
    "MAMBA_CACHE_MODE_WITH_PREFIX_CACHING",
    "ModelCapabilities",
    "NATIVE_ARCH",
    "NATIVE_DENSE_ARCH",
    "capabilities_for_config",
    "component_model_folder",
    "arch_name_for",
    "wrapper_class_for",
    "register_native",
    "register_native_model_class",
    "register_plugin",
]
