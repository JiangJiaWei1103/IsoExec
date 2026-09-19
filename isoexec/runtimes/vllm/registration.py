"""vLLM registration of the unified-model host (design 04 section 2 item 1).

``ModelRegistry.register_model(arch, cls)`` with the wrapper CLASS OBJECT plus
``hf_overrides={"architectures": [ARCH]}``; one wrapper class per CAPABILITY TUPLE, since vLLM caches
``_ModelInfo`` (``is_hybrid``, ``supports_mrope``, ...) per registered arch and a class can never
answer differently across runs. Hybrid (GDN) models additionally need vLLM's hybrid config pass, which
vLLM selects by architecture name -- the name ``hf_overrides`` just replaced.

**Class object, not the ``"module:Class"`` string.** vLLM keeps both forms
(``registry.py:1001-1015``): a string becomes a ``_LazyRegisteredModel`` whose ``_ModelInfo`` is
computed by spawning a CUDA-free SUBPROCESS that imports the module, and is then cached on disk under
``VLLM_CACHE_ROOT/modelinfos`` keyed by the module's bytes; a class object becomes a
``_RegisteredModel`` whose ``_ModelInfo`` is computed in-process by ``from_model_cls``
(``registry.py:804-809``). Our ``_ModelInfo`` answers (``is_hybrid`` above all) are a property of the
CHECKPOINT, not of the module bytes -- so a disk cache keyed by module bytes is a cache keyed by the
wrong thing, and a subprocess import is a second, slower copy of an import this process has to do
anyway. The class object removes both. Registration then simply repeats per process, which is what
the general plugin (``vllm_plugin.register``) already does in every worker.

**Two entry points, deliberately separate.** ``arch_name_for``/``capabilities_for_config``/
``_hf_overrides_for`` are PURE: they answer off the canonical ``ModelConfig`` and import neither vLLM
nor ``wrapper``. That is what the DRIVER needs to fill in ``hf_overrides`` before the engine
exists. ``_register_model_to_vllm`` is the install, and it is the only function here that imports
the wrapper module (through ``wrapper_class_for``).

Nothing here runs at import (A20), and importing this module initializes no CUDA -- pinned by
``test_registration_cpu.py``. ``register_plugin`` is the per-process install the
general plugin calls.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass

from ...schema import GDN, ModelConfig, decoder_rows
from .loader import LOAD_FORMAT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelCapabilities:
    """The protocol answers vLLM reads off the class."""

    is_hybrid: bool
    supports_mrope: bool = True


#: capability tuple -> (vLLM architecture name, the wrapper class's attribute name in
#: ``wrapper``). The class is named rather than imported so that this table -- and every pure
#: function over it -- costs no import of the wrapper module.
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
    """The wrapper CLASS OBJECT for ``caps``. The one function here that imports the wrapper module.

    Deferred to call time (not a module-level import) so that the pure half of this module -- what the
    driver calls to fill in ``hf_overrides`` -- stays free of the wrapper's own import graph.
    """
    from . import wrapper

    return getattr(wrapper, _CLASS_BY_CAPS[caps][1])


def _hf_overrides_for(caps: ModelCapabilities, existing: dict | None = None) -> dict:
    out = dict(existing or {})
    out["architectures"] = [arch_name_for(caps)]
    return out


def _register_model_to_vllm() -> tuple[str, ...]:
    """Register EVERY shipped capability tuple as a CLASS OBJECT and map the hybrid name onto vLLM's
    ``HybridAttentionMambaModelConfig`` pass (``mamba_block_size`` / page unification).

    Idempotent, and repeated per process: the driver runs it before ``LLM(...)`` because vLLM resolves
    the architecture while building the engine config, and the general plugin runs it again in every
    worker subprocess. Importing the wrapper is what makes ``_ModelInfo`` computable in-process
    (``_RegisteredModel.from_model_cls``); it is the same import the worker performs a moment later to
    build the model, so it is paid once either way.
    """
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


#: The capture posture design section 3.1 pins for this host TODAY: full graphs for pure-decode
#: batches, and NO compilation -- ``CompilationMode.NONE`` (0), so nothing stands between the
#: contracted op bindings and the GPU and the replayed graph is the instruction stream the eager pass
#: emitted. Mixed and prefill batches run eagerly under this mode.
DEFAULT_CUDAGRAPH_MODE = "FULL_DECODE_ONLY"

#: vLLM's own ssm-state dtype for a hybrid model under batch invariance. ``"auto"`` would follow the
#: model dtype to bf16.
MAMBA_SSM_CACHE_DTYPE = "float32"

#: vLLM's joint prefix-caching lattice for a hybrid model: cache the mamba state of the last token of
#: each SCHEDULER STEP (and at block boundaries). ``"all"`` -- a state at every block boundary -- is
#: what vLLM picks for a model whose class declares ``supports_mamba_prefix_caching``; this host does
#: not, so vLLM would resolve to align anyway. Asking for it explicitly makes the request the
#: deployment's rather than a default's, and it is what ``install_refusals`` checks for.
MAMBA_CACHE_MODE_WITH_PREFIX_CACHING = "align"


def _engine_kwargs_for_model(
    kwargs: dict,
    cfg: ModelConfig,
    *,
    enable_prefix_caching: bool = False,
    enable_chunked_prefill: bool = False,
    cudagraph_mode: str = DEFAULT_CUDAGRAPH_MODE,
) -> dict:
    """Mutate/return vLLM ``LLM`` kwargs for the unified-model host.

    What it describes: our architecture (``hf_overrides``), the CUSTOM varlen-ns1 attention backend,
    the ``isoexec`` load format, raw (pre-truncation) logprobs, the capture posture, and -- when the
    caller asks for them -- prefix caching and chunked prefill with the cache settings a hybrid model
    needs for them to be bitwise.

    ``load_format="isoexec"`` selects the registered no-op loader (``loader.py``). The model
    loads itself in ``__init__`` through ``shard()``, so vLLM's default loader would open the whole
    checkpoint only for the model to discard the iterator it produced.

    Capture is selected by ``cudagraph_mode``. ``enforce_eager`` is derived from that mode so an
    inherited engine flag cannot silently override it during vLLM configuration resolution.
    Compilation remains disabled, and every capture gets an eager warmup for kernel admission.

    **Prefix caching and chunked prefill are parameters, not constants.** They used to be pinned off
    here (``kwargs["enable_prefix_caching"] = False``), which made a whole class of deployment
    unrepresentable rather than refused. Design section 3.1 admits both; ``install_refusals`` is what
    checks that a hybrid model's prefix caching landed in vLLM's ``align`` lattice, and that lattice
    requires chunked prefill, so asking for prefix caching without chunked prefill on a hybrid model
    is a refusal at install rather than a silent correction here.
    """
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
        compilation = {
            field.name: getattr(compilation, field.name)
            for field in fields(compilation)
            if field.init and not (field.default is None and getattr(compilation, field.name) is None)
        }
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
    """Per-process installs for the unified-model host (driver, EngineCore and every worker):
    architecture registration, the CUSTOM varlen backend (registration is an import side effect that
    must precede backend resolution), and the two sampler pins. Kernel installs that need a CUDA device
    happen in the wrapper's own construction. Idempotent."""
    global _PLUGIN_INSTALLED
    # Explicit API registration must survive spawned worker processes. vLLM
    # forwards its VLLM_* environment namespace to remote workers as well.
    os.environ['VLLM_ISOEXEC_REGISTERED'] = '1'
    if _PLUGIN_INSTALLED:
        return
    _PLUGIN_INSTALLED = True
    # `compat.check_vllm_compat` -- the machine-checkable inventory of the vLLM symbols this adapter
    # patches, vendors, reads and registers -- used to run HERE. It cannot: it resolves each symbol by
    # importing the module that defines it, and one of those (`mamba/gdn/qwen_gdn_linear_attn`) pulls
    # vLLM's FLA ops, whose `utils.py:123 get_available_device` calls triton's `get_current_target` ->
    # `torch.cuda.current_device()`, which CREATES A CUDA CONTEXT. This function runs in every vLLM
    # process from the general plugin, before vLLM has chosen the worker's device, and design 00
    # section 3.0 / the vLLM audit's build-step 2 require the plugin to initialize no CUDA. It now runs
    # from the wrapper's `__init__` (`_check_vllm_surface`), which is inside `load_model`, after the
    # device is set -- still the first point guaranteed to be inside a vLLM runtime, and now also the
    # first point at which a CUDA context is legitimate.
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

    # vLLM vetoes its own GDN_ATTN backend under VLLM_BATCH_INVARIANT because ITS GDN kernels are not
    # batch-invariant. Ours are (pinned FLA autotune configs + the cpr recurrence), and the backend class
    # we inherit from vLLM supplies page/slot metadata only -- never the recurrence. The veto is resolved
    # in `Platform.update_block_size_for_backend`, which runs in EVERY executor (uniproc, multiproc, ray)
    # before any model is built, so the lift belongs here in the per-process plugin rather than in the
    # engine actor: `install_gdn_engine_patch()` in vllm_engine.py runs too late for the worker procs.
    # The bridge host lifted it from `vllm_plugin.register_isoexec_plugin`; the unified host must too.
    if os.environ.get("ISOEXEC_GDN") == "1":
        from .gdn_engine_patch import lift_gdn_batch_invariance_veto

        lift_gdn_batch_invariance_veto()

    print("[ISOEXEC-PLUGIN] unified-model host registered (CUSTOM varlen backend, sampler pins)", flush=True)


__all__ = [
    "LOAD_FORMAT",
    "DEFAULT_CUDAGRAPH_MODE",
    "MAMBA_SSM_CACHE_DTYPE",
    "MAMBA_CACHE_MODE_WITH_PREFIX_CACHING",
    "ModelCapabilities",
    "capabilities_for_config",
    "arch_name_for",
    "wrapper_class_for",
    "register_plugin",
]
