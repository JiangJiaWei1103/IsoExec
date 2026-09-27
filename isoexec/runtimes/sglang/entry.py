"""Explicit SGLang model registration and deployment kwargs. Entry class names route engine
construction while retaining the checkpoint config class needed for hybrid scheduling.
"""

from __future__ import annotations

import json
import logging
import os

from isoexec.schema import ModelConfig, RunConfig
from isoexec.runtimes.vllm.registration import (
    ModelCapabilities,
    arch_name_for,
    capabilities_for_config,
)
from isoexec.runtimes.sglang import attn_backend as sgl_attn_backend
from isoexec.runtimes.sglang import install as sgl_install
from isoexec.runtimes.sglang import weights
from isoexec.runtimes.sglang.wrapper import UnifiedModelSGLangWrapper

logger = logging.getLogger(__name__)

#: What ``SGLANG_EXTERNAL_MODEL_PACKAGE`` must be set to for the registry to find ``EntryClass``.
SGLANG_EXTERNAL_MODEL_PACKAGE = "isoexec.runtimes.sglang"

#: json-model-override keys this host reads off the ``hf_config`` (SGLang ``setattr``s them verbatim).
MODEL_PATH_KEY = "isoexec_model_path"
RUN_CONFIG_KEY = "isoexec_run_config"

# Optional model-folder override; routing comes from the raw checkpoint and the value must agree.
COMPONENT_MODEL_KEY = "isoexec_component_model"

# Pin request capacity before model load so CPR pools and the engine use one bound.
MAX_RUNNING_REQUESTS_DEFAULT = 256

DENSE_ARCH = arch_name_for(ModelCapabilities(is_hybrid=False, supports_mrope=True))
HYBRID_ARCH = arch_name_for(ModelCapabilities(is_hybrid=True, supports_mrope=True))


# the entry classes -- the class name is the architecture string SGLang dispatches on


def _named(name: str, base=UnifiedModelSGLangWrapper):
    """A subclass of the wrapper whose ``__name__`` is the architecture string."""
    return type(name, (base,), {"ARCH": name, "__doc__": f"SGLang entry class for architecture {name!r}."})


IsoExecUnifiedModelForCausalLM = _named(DENSE_ARCH)
IsoExecUnifiedModelHybridForCausalLM = _named(HYBRID_ARCH)

#: SGLang's registry reads this attribute; a list registers several classes from one module.
EntryClass = [IsoExecUnifiedModelHybridForCausalLM, IsoExecUnifiedModelForCausalLM]


ARCH_CLASSES = {c.__name__: c for c in EntryClass}


def arch_for(cfg: ModelConfig) -> str:
    """The architecture string for a canonical config (capability tuple -> name; the vLLM host's rule)."""
    return arch_name_for(capabilities_for_config(cfg))


# the deployment posture


def json_model_override_args(
    cfg: ModelConfig,
    model_path: str,
    run_config: RunConfig | None = None,
) -> dict:
    """Build model overrides carrying the architecture, checkpoint path, text-only flag and
    optional RunConfig. language_model_only belongs on the HF config so SGLang does not attach
    vision preprocessing.
    """
    out: dict = {
        "architectures": [arch_for(cfg)],
        "language_model_only": True,
        MODEL_PATH_KEY: os.path.abspath(model_path),
    }
    from isoexec.schema import MLA
    if any(isinstance(m, MLA) for m, _ in cfg.layers):
        # SGLang derives its native MLA pool geometry from the source architecture
        # membership. Our verified class remains first and owns execution.
        import json
        with open(os.path.join(model_path, "config.json")) as source:
            original = json.load(source)["architectures"]
        out["architectures"] += [name for name in original if name not in out["architectures"]]
    if run_config is not None:
        out[RUN_CONFIG_KEY] = sgl_install.run_config_to_dict(run_config)
    return out


def _engine_kwargs_for_model(
    kwargs: dict,
    cfg: ModelConfig,
    model_path: str,
    run_config: RunConfig | None = None,
) -> dict:
    """Set engine kwargs required by the IsoExec deployment contract, including the registered
    attention backend. Leave rl_on_policy_target unset.
    """
    kwargs.setdefault("max_running_requests", MAX_RUNNING_REQUESTS_DEFAULT)
    kwargs.setdefault("model_path", model_path)
    kwargs.setdefault("tokenizer_path", model_path)
    kwargs["json_model_override_args"] = json.dumps(
        json_model_override_args(cfg, model_path, run_config)
    )
    kwargs["enable_deterministic_inference"] = True
    # rl_on_policy_target is deliberately not set (M7-S3). Any value makes SGLang's sampler compute the
    # returned logprobs as log_softmax(logits.bfloat16().div(T).bfloat16()) (sampler.py:186-193); unset +
    # deterministic keeps the fp32 divide (:220) and the rowinv log_softmax the trainer runs (:230-234).
    kwargs["attention_backend"] = sgl_attn_backend.BACKEND_NAME
    kwargs["sampling_backend"] = "pytorch"
    kwargs["moe_runner_backend"] = "triton"
    kwargs["bf16_gemm_backend"] = "torch"
    # Only attention-only models admit cached prefixes and chunked prefill.
    # GDN cannot resume unscanned prefixes; callers may disable admitted features.
    if sgl_install._has_gdn_rows(cfg) is not False:
        # Includes "unknown" (a config-shaped stand-in rather than the canonical ModelConfig): the
        # posture a caller cannot justify is the refusing one.
        kwargs["disable_radix_cache"] = True
        kwargs["chunked_prefill_size"] = -1
    else:
        kwargs.setdefault("disable_radix_cache", False)
        kwargs.setdefault("chunked_prefill_size", -1)
        if not kwargs["disable_radix_cache"]:
            # Hybrid config classes allocate a mamba pool even without linear rows.
            # Pin its size when radix caching removes the max_running_requests fallback.
            kwargs.setdefault("max_mamba_cache_size", kwargs["max_running_requests"])
    # Capture defaults off. When requested, admit full decode graphs and no prefill
    # capture; pin both phases rather than inheriting upstream defaults.
    kwargs.setdefault("disable_cuda_graph", True)
    if not kwargs["disable_cuda_graph"]:
        kwargs["cuda_graph_backend_decode"] = sgl_install.CAPTURE_DECODE_BACKEND
        kwargs["cuda_graph_backend_prefill"] = sgl_install.CAPTURE_PREFILL_BACKEND
    # Disable padding: SGLang leaves padded input_ids stale and maps padded requests
    # to slot zero, which could overwrite a live CPR request.
    kwargs["disable_cuda_graph_padding"] = True
    kwargs.setdefault("max_running_requests", MAX_RUNNING_REQUESTS_DEFAULT)
    kwargs["dtype"] = "bfloat16"
    kwargs["kv_cache_dtype"] = "auto"
    if isinstance(cfg, ModelConfig) and cfg.model_id.startswith('mimo/'):
        # Scheduler config parsing precedes external-model registry imports in
        # spawned workers. The released config is a Qwen2Config subclass with
        # one MTP metadata field; execution still resolves to our verified class.
        kwargs.setdefault("trust_remote_code", True)
    from isoexec.schema import MLA
    has_mla = any(isinstance(m, MLA) for m, _ in cfg.layers)
    kwargs["page_size"] = 16 if has_mla else 1
    if has_mla:
        kwargs["disable_radix_cache"] = True
        kwargs["chunked_prefill_size"] = -1
    kwargs["custom_weight_loader"] = [weights.LOADER_PATH, weights.FULL_LOADER_PATH, weights.STREAMING_FULL_LOADER_PATH]  # the checksum-gated direct loader (section 6)
    kwargs.setdefault("disable_overlap_schedule", True)
    kwargs.setdefault("skip_tokenizer_init", True)
    kwargs.setdefault("tp_size", 1)
    return kwargs


class RegistrationError(RuntimeError):
    """The registry does not hold OUR class for an architecture string we published."""


def assert_registered(model_registry=None) -> dict:
    """Verify registry entries are the expected class objects and return registration status. Raise
    RegistrationError with import diagnostics rather than allowing SGLang's fallback model to
    hide a failed registration.
    """
    if model_registry is None:
        # Imported here, never at module scope: the import is what runs
        # ``ModelRegistry.register(SGLANG_EXTERNAL_MODEL_PACKAGE, overwrite=True)``, and it must see
        # the environment variable this module's ``_register_model_to_sglang`` has just set.
        from sglang.srt.models.registry import ModelRegistry

        model_registry = ModelRegistry
    out = {}
    for arch, cls in ARCH_CLASSES.items():
        got = model_registry.models.get(arch)
        if got is cls:
            out[arch] = "registered"
            continue
        if got is None:
            cause = _import_error()
            why = (
                f"re-importing it here raises {type(cause).__name__}: {cause}"
                if cause is not None
                else "re-importing it here succeeds, so the registry was built BEFORE the environment "
                "variable was set (_register_model_to_sglang must run before sglang.srt.models.registry "
                "is first imported)"
            )
            raise RegistrationError(
                f"SGLang's ModelRegistry has no entry for architecture {arch!r} after registering "
                f"{SGLANG_EXTERNAL_MODEL_PACKAGE!r}. import_model_classes swallows import errors under "
                "strict=False, and resolve_model_cls would then fall back to TransformersForCausalLM -- a "
                f"different model with different numerics, silently. {why}"
            ) from cause
        raise RegistrationError(
            f"SGLang's ModelRegistry maps architecture {arch!r} to {got!r} ({getattr(got, '__module__', '?')}), "
            f"not to this module's {cls!r} ({cls.__module__}). Two copies of "
            f"{SGLANG_EXTERNAL_MODEL_PACKAGE!r} on sys.path resolve to two different classes; the engine "
            "would build the other one."
        )
    return out


def _import_error() -> BaseException | None:
    """Re-run the import SGLang swallowed, so the refusal carries the actual traceback."""
    import importlib

    try:
        importlib.import_module(SGLANG_EXTERNAL_MODEL_PACKAGE + ".entry")
    except BaseException as e:  # noqa: BLE001 -- this IS the error we are reporting
        return e
    return None


def _register_model_to_sglang(environ: dict | None = None, *, verify: bool = True) -> str:
    """Set the external-model package before SGLang imports its registry, then verify registration.
    ``verify=False`` only stamps the launcher environment.
    """
    env = os.environ if environ is None else environ
    env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = SGLANG_EXTERNAL_MODEL_PACKAGE
    if verify:
        assert_registered()
        # Register in the launcher before ServerArgs checks backend allowlists.
        # The wrapper repeats registration in the scheduler process.
        sgl_attn_backend.install_attention_backend()
    return SGLANG_EXTERNAL_MODEL_PACKAGE


__all__ = [
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "COMPONENT_MODEL_KEY",
    "MODEL_PATH_KEY",
    "RUN_CONFIG_KEY",
    "MAX_RUNNING_REQUESTS_DEFAULT",
    "DENSE_ARCH",
    "HYBRID_ARCH",
    "IsoExecUnifiedModelForCausalLM",
    "IsoExecUnifiedModelHybridForCausalLM",
    "EntryClass",
    "ARCH_CLASSES",
    "arch_for",
    "json_model_override_args",
    "assert_registered",
    "RegistrationError",
]
