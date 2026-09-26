"""vLLM registration of the unified-model host."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass

from ...schema import GDN, ModelConfig, decoder_rows
from ..engine_ops import BindingError
from .loader import LOAD_FORMAT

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


#: ``additional_config["isoexec"][...]``: the model folder this engine builds its model from (e.g.
#: ``"isoexec.models.qwen3_5_35b_experimental"``). Absent is REFUSED at install
#: it is ROUTED from the checkpoint (``models.component_folder_for``) and this key only has to
#: agree: there is no second model tier behind it.
#:
#: It lives here, with vLLM's other engine kwargs, because it IS one: SGLang states the same choice
#: under its own name on its own carrier (``runtimes/sglang/entry.COMPONENT_MODEL_KEY``), so there
#: is no fleet-wide spelling to share -- only the model folder the two keys both name, which
#: :func:`isoexec.models.build_component_model` turns into a model for either host.
COMPONENT_MODEL_KEY = "component_model"


def component_model_folder(vllm_config, model_path: str) -> str:
    """The model folder this engine builds from, ROUTED from the checkpoint's own architecture.

    Which model a checkpoint IS is not a deployment choice -- it is the same fact
    ``models.config_for`` has always read off ``config.json`` -- so this derives the answer through
    :func:`~isoexec.models.component_folder_for` rather than requiring a deployment to restate it.
    A folder that could be stated independently of the checkpoint is a folder that could be stated
    WRONGLY, and the symptom of that is an execution-digest mismatch hours into a run.

    ``additional_config["isoexec"][COMPONENT_MODEL_KEY]`` is still read, for the deployments that
    set it: a value that AGREES is accepted and one that disagrees is refused here, by name. It is
    no longer how the folder is chosen, and the trainer's half of the same decision
    (``integrations/skyrl/model_folder.resolve``) routes the same checkpoint through the same
    function, so the two sides cannot name two models.
    """
    from ...models import component_folder_for
    from .wrapper import read_hf_config_dict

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
    from . import wrapper

    return getattr(wrapper, _CLASS_BY_CAPS[caps][1])


def _hf_overrides_for(caps: ModelCapabilities, existing: dict | None = None) -> dict:
    out = dict(existing or {})
    out["architectures"] = [arch_name_for(caps)]
    return out


def _register_model_to_vllm() -> tuple[str, ...]:
    """Register supported wrapper classes and vLLM's hybrid attention/Mamba configuration."""
    from vllm.model_executor.models.registry import ModelRegistry

    names = []
    for caps, (name, _attr) in _CLASS_BY_CAPS.items():
        ModelRegistry.register_model(name, wrapper_class_for(caps))
        names.append(name)
        if caps.is_hybrid:
            from vllm.model_executor.models.config import (
                MODELS_CONFIG_MAP,
                HybridAttentionMambaModelConfig,
            )

            MODELS_CONFIG_MAP.setdefault(name, HybridAttentionMambaModelConfig)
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
    """A vLLM config dataclass as a dict, without the fields whose value is just their ``None`` default.

    RECURSIVE, because the caller does not consume this dict -- vLLM does, after a ROUND TRIP. SkyRL
    serializes these kwargs to a CLI argument and vLLM re-parses them (``arg_utils.from_cli_args``),
    and an unset field survives that trip as an explicit ``null`` rather than an absent key. Several
    of vLLM's nested ``pass_config`` fields are declared ``bool`` while defaulting to ``None``, so a
    re-parsed ``null`` fails validation on a config the caller never asked for:

        pass_config.enable_qk_norm_rope_fusion
          Input should be a valid boolean [input_value=None]

    Filtering only the top level left those nested defaults in, which is why this surfaced as a vLLM
    validation error 90 seconds into engine startup rather than here.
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
    compilation = kwargs.get("compilation_config")
    if isinstance(compilation, str):
        try:
            compilation = json.loads(compilation)
        except json.JSONDecodeError as error:
            raise ValueError("compilation_config: expected a JSON object") from error
    if compilation is None:
        compilation = {}
    if is_dataclass(compilation) and not isinstance(compilation, type):
        compilation = _drop_unset(compilation)
    if not isinstance(compilation, Mapping):
        raise ValueError("compilation_config: expected a mapping, dataclass, or JSON object")
    compilation = dict(compilation)
    compilation["mode"] = 0  # CompilationMode.NONE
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
    _PLUGIN_INSTALLED = True
    # Defer compatibility imports until worker device setup; plugin import must not initialize CUDA.
    _register_model_to_vllm()
    # The `isoexec` load format: `get_model_loader` resolves it worker-side, so the registration has
    # to exist in the worker, not only where the kwargs were built.
    from .loader import install_loader

    install_loader()
    from ...ops.attention import (
        varlen_backend,  # noqa: F401  -- @register_backend(CUSTOM)
    )
    from .vllm_patches import (
        patch_vllm_cumem_sleep,
        patch_vllm_sampler_logprobs_rowinv,
        patch_vllm_sampler_temperature,
    )

    patch_vllm_sampler_logprobs_rowinv()
    patch_vllm_sampler_temperature()
    # In every worker process, before any engine sleeps: see the patch for the vLLM 0.28 double unmap.
    patch_vllm_cumem_sleep()

    # IsoExec supplies the deterministic GDN core required by batch-invariant execution.
    if os.environ.get("ISOEXEC_GDN") == "1":
        from .gdn_engine_patch import lift_gdn_batch_invariance_veto

        lift_gdn_batch_invariance_veto()

    print("[ISOEXEC-PLUGIN] unified-model host registered (CUSTOM varlen backend, sampler pins)", flush=True)


__all__ = [
    "COMPONENT_MODEL_KEY",
    "LOAD_FORMAT",
    "DEFAULT_CUDAGRAPH_MODE",
    "MAMBA_SSM_CACHE_DTYPE",
    "MAMBA_CACHE_MODE_WITH_PREFIX_CACHING",
    "ModelCapabilities",
    "capabilities_for_config",
    "component_model_folder",
    "arch_name_for",
    "wrapper_class_for",
    "register_plugin",
]
