"""``EntryClass`` for SGLang's external-model-package loader (design 04 section 4 item 1).

SGLang resolves a checkpoint's architecture through ``srt/models/registry.py``: it imports EVERY
module of ``SGLANG_EXTERNAL_MODEL_PACKAGE`` and collects each module's ``EntryClass``, keying it by
the CLASS NAME. The class name is therefore the architecture string, and this module is the only one
in the package that defines ``EntryClass`` -- everything else must import side-effect-free (A20).

The architecture strings are the SAME ones the vLLM host registers
(``runtimes/vllm/registration.py``: one name per CAPABILITY TUPLE, derived from the canonical
``ModelConfig``'s own records), so a checkpoint maps to one arch string regardless of which engine
hosts it. They are put on the checkpoint's config with ``--json-model-override-args``, which SGLang
``setattr``s onto the ``hf_config``; because SGLang's hybrid-GDN detection keys on the config CLASS
(``configs/hybrid_arch.py::hybrid_gdn_config`` -> ``isinstance(cfg, Qwen3_5MoeConfig)``) and NOT on
the architecture name, replacing the name keeps the linear-attention memory pools, the hybrid
scheduler and the KV-cache configurator intact while routing model construction to us.

``_engine_kwargs_for_model`` is the one place the deployment posture lives: every ``auto`` this
host refuses (``install.install_refusals``) is pinned here, so a gate that builds its kwargs through
this function is admissible by construction and a deployment that does not is refused loudly.
"""

from __future__ import annotations

import json
import logging
import os

from ...schema import ModelConfig, RunConfig
from ..vllm.registration import (
    ModelCapabilities,
    arch_name_for,
    capabilities_for_config,
)
from . import attn_backend as sgl_attn_backend
from . import install as sgl_install
from . import weights
from .wrapper import UnifiedModelSGLangWrapper

logger = logging.getLogger(__name__)

#: What ``SGLANG_EXTERNAL_MODEL_PACKAGE`` must be set to for the registry to find ``EntryClass``.
SGLANG_EXTERNAL_MODEL_PACKAGE = "isoexec.runtimes.sglang"

#: json-model-override keys this host reads off the ``hf_config`` (SGLang ``setattr``s them verbatim).
MODEL_PATH_KEY = "isoexec_model_path"
RUN_CONFIG_KEY = "isoexec_run_config"

#: The MODEL TIER a deployment asks for: the model folder whose ``Model`` and ``import_hf`` this
#: engine builds an ``isoexec.nn`` component model from, or absent for the incumbent ``common.Stack``.
#:
#: The same declaration vLLM takes as ``additional_config["isoexec"]["component_model"]``
#: (``runtimes/vllm/registration.COMPONENT_MODEL_KEY``), through THIS host's own door. SGLang hands a model class only
#: ``config`` and ``quant_config``, so every deployment fact this host reads travels on the config as
#: a json-model-override key -- which is how ``isoexec_model_path`` and ``isoexec_run_config`` already
#: arrive, and this is the third of them, not a new mechanism.
#:
#: It names a FOLDER and not a boolean for the reason the vLLM key does: ``models/__init__.py`` routes
#: a checkpoint to the folder whose ``config.py`` imports it and that routing has NOT been extended to
#: the component tier, because extending it flips the fleet default. Absent is the incumbent and is
#: not a fallback -- nothing here resolves a folder from the checkpoint.
COMPONENT_MODEL_KEY = "isoexec_component_model"

#: The pinned request-slot bound (M7-S6). ``ServerArgs.max_running_requests=None`` is an ``auto``: the
#: KV-cache configurator derives the bound from free memory and carves a mamba pool this host never
#: uses. It is also the number the wrapper sizes the cpr GDN state pools from
#: (``wrapper._state_capacity``), and a pool sized from a guess is a pool that can disagree with the
#: live ``req_to_token_pool``. 256 is exactly the guess ``_state_capacity`` used to make, so a caller
#: that pins nothing keeps today's capacity -- now stated on the ServerArgs, where the engine sees it too.
MAX_RUNNING_REQUESTS_DEFAULT = 256

DENSE_ARCH = arch_name_for(ModelCapabilities(is_hybrid=False, supports_mrope=True))
HYBRID_ARCH = arch_name_for(ModelCapabilities(is_hybrid=True, supports_mrope=True))


# ======================================================================================================
# the entry classes -- the class NAME is the architecture string SGLang dispatches on
# ======================================================================================================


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


# ======================================================================================================
# the deployment posture
# ======================================================================================================


def json_model_override_args(
    cfg: ModelConfig,
    model_path: str,
    run_config: RunConfig | None = None,
    *,
    component_model: str | None = None,
) -> dict:
    """The ``--json-model-override-args`` payload: our architecture, the checkpoint path the wrapper
    builds from, ``language_model_only`` (the tiny/production checkpoints carry a ``vision_config``, and a
    text-only host must not have SGLang wire an image processor or mrope rows onto the batch -- the flag
    goes on the CONFIG, not on ServerArgs, whose ``--language-model-only`` is an allowlist of one
    architecture), and the RunConfig when the caller pins one."""
    out: dict = {
        "architectures": [arch_for(cfg)],
        "language_model_only": True,
        MODEL_PATH_KEY: os.path.abspath(model_path),
    }
    from ...schema import MLA
    if any(isinstance(m, MLA) for m, _ in cfg.layers):
        # SGLang derives its native MLA pool geometry from the source architecture
        # membership. Our verified class remains first and owns execution.
        import json
        with open(os.path.join(model_path, "config.json")) as source:
            original = json.load(source)["architectures"]
        out["architectures"] += [name for name in original if name not in out["architectures"]]
    if run_config is not None:
        out[RUN_CONFIG_KEY] = sgl_install.run_config_to_dict(run_config)
    if component_model is not None:
        out[COMPONENT_MODEL_KEY] = component_model
    return out


def _engine_kwargs_for_model(
    kwargs: dict,
    cfg: ModelConfig,
    model_path: str,
    run_config: RunConfig | None = None,
    *,
    component_model: str | None = None,
) -> dict:
    """Mutate/return ``sglang.Engine`` kwargs for the unified-model host.

    Every knob ``install.install_refusals`` insists on is pinned here (and the one it insists stays UNSET
    -- ``rl_on_policy_target`` -- is left alone): deterministic inference on, OUR registered attention
    backend (M7-S1: ``attn_backend.BACKEND_NAME``, which writes the KV through SGLang's pool seam and
    runs the pinned trainer kernel over it -- the deployment and the kernel are now the same object,
    where before the host rode an ``fa3`` deployment whose kernel it never called), the pytorch sampler,
    the MoE/GEMM ``auto``s named, radix cache and chunked prefill off, eager only, TP-only topology.
    """
    kwargs.setdefault("max_running_requests", MAX_RUNNING_REQUESTS_DEFAULT)
    kwargs.setdefault("model_path", model_path)
    kwargs.setdefault("tokenizer_path", model_path)
    kwargs["json_model_override_args"] = json.dumps(
        json_model_override_args(cfg, model_path, run_config, component_model=component_model)
    )
    kwargs["enable_deterministic_inference"] = True
    # rl_on_policy_target is deliberately NOT set (M7-S3). Any value makes SGLang's sampler compute the
    # returned logprobs as log_softmax(logits.bfloat16().div(T).bfloat16()) (sampler.py:186-193); unset +
    # deterministic keeps the fp32 divide (:220) and the rowinv log_softmax the trainer runs (:230-234).
    kwargs["attention_backend"] = sgl_attn_backend.BACKEND_NAME
    kwargs["sampling_backend"] = "pytorch"
    kwargs["moe_runner_backend"] = "triton"
    kwargs["bf16_gemm_backend"] = "torch"
    # M7-S8: prefix reuse is decided by the MODEL, not by the host. An attention-only config
    # (full_attention_interval=1, no GDN rows) resumes from a cached prefix in the paged varlen kernel
    # by construction, so the radix cache and chunked prefill are admitted for it; any GDN row and both
    # stay off, because the cpr chain cannot resume a prefix it did not scan and SGLang's own mamba
    # prefix reuse rides an int8 checkpoint pool whose rounding is not this host's.
    # `setdefault` on the admitted side only: a caller may leave them off, but may not turn them ON
    # where the model refuses them.
    if sgl_install._has_gdn_rows(cfg) is not False:
        # Includes "unknown" (a config-shaped stand-in rather than the canonical ModelConfig): the
        # posture a caller cannot justify is the refusing one.
        kwargs["disable_radix_cache"] = True
        kwargs["chunked_prefill_size"] = -1
    else:
        kwargs.setdefault("disable_radix_cache", False)
        kwargs.setdefault("chunked_prefill_size", -1)
        if not kwargs["disable_radix_cache"]:
            # SGLang picks the hybrid KV configurator off the config CLASS (`Qwen3_5Config`), not off
            # the layer types, so an attention-only checkpoint still gets a mamba pool sized -- and
            # `_handle_max_mamba_cache` has exactly two branches that survive a model with no linear
            # rows: an explicit `max_mamba_cache_size`, or `disable_radix_cache` + a pinned
            # `max_running_requests`. Turning the radix cache ON takes the second one away, and the
            # auto branch asserts `stage_per_req > 0` -- zero, because there is no mamba state to
            # size. Pin the value the radix-off branch would have derived; this host never reads that
            # pool either way.
            kwargs.setdefault("max_mamba_cache_size", kwargs["max_running_requests"])
    # CAPTURE (design 04 section 3.2 decision 5; M7-S1 part 3). Off by DEFAULT, not by refusal: a
    # caller who wants decode CUDA graphs passes `disable_cuda_graph=False` and gets the whole posture
    # pinned around it. The posture is stated in full because SGLang's own defaults are not this
    # host's: the decode phase captures whole graphs (`full`, no compilation between the contracted op
    # bindings and the GPU) and the prefill phase captures NOTHING (upstream's CUDA default there is
    # `breakable`, which would turn a second, unmeasured capture path on the moment the boolean
    # flips). `install_refusals` refuses any other combination, so these are pins, not preferences.
    kwargs.setdefault("disable_cuda_graph", True)
    if not kwargs["disable_cuda_graph"]:
        kwargs["cuda_graph_backend_decode"] = sgl_install.CAPTURE_DECODE_BACKEND
        kwargs["cuda_graph_backend_prefill"] = sgl_install.CAPTURE_PREFILL_BACKEND
    # The padding posture was pinned before capture landed and is unchanged by it:
    # SGLang does NOT zero the padded input_ids (decode_cuda_graph_runner.py, "Padded tokens aren't read,
    # so skip zeroing") and DOES zero the padded req_pool_indices (cuda_graph_buffer_registry.py:535). A
    # padded decode row would therefore embed stale token ids and write its cpr GDN state into request
    # SLOT 0 -- a live request's state. This model reads input_ids (the embedding, and HASH routing
    # declares it a side input), so padding is not harmless for it the way it is for SGLang's own models.
    kwargs["disable_cuda_graph_padding"] = True
    kwargs.setdefault("max_running_requests", MAX_RUNNING_REQUESTS_DEFAULT)
    kwargs["dtype"] = "bfloat16"
    kwargs["kv_cache_dtype"] = "auto"
    if isinstance(cfg, ModelConfig) and cfg.model_id.startswith('mimo/'):
        # Scheduler config parsing precedes external-model registry imports in
        # spawned workers. The released config is a Qwen2Config subclass with
        # one MTP metadata field; execution still resolves to our verified class.
        kwargs.setdefault("trust_remote_code", True)
    from ...schema import MLA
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
    """Assert ``ModelRegistry.models[arch] is`` our entry class, for both architecture strings.

    This is the whole reason the function exists (SGLang audit 2026-09-05, build-step 1). SGLang's
    ``import_model_classes`` (``srt/models/registry.py:92-127``) imports every module of the external
    package under ``strict=False`` and **swallows** any exception with a ``logger.warning``; the arch
    then simply is not in ``ModelRegistry.models``, and ``_normalize_archs`` (``:61-76``) quietly
    appends ``TransformersForCausalLM`` as a fallback. So a typo, a missing dependency or a circular
    import inside this package does not raise -- it silently serves the checkpoint on the HF
    Transformers backend, whose numerics are nobody's contract. An identity check is also what catches
    the package being importable under two names (a second copy on ``sys.path``): the registry would
    hold a DIFFERENT class object with the same name.

    Returns ``{arch: "registered"}``. Raises ``RegistrationError`` naming the real import error.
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
    """Point SGLang's registry at this package. Must run BEFORE ``sglang.srt.models.registry`` is
    imported (the module-level ``ModelRegistry.register(external_pkg)`` reads the env once), which is
    why the verification lives here: setting the variable and checking that it took are one step.

    ``verify=False`` is for callers that only want the environment stamped (a launcher that will not
    import sglang in this process); it leaves the silent-HF-fallback hole open, so it is never the
    default.
    """
    env = os.environ if environ is None else environ
    env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = SGLANG_EXTERNAL_MODEL_PACKAGE
    if verify:
        assert_registered()
        # The attention backend, in THIS process: ServerArgs resolution reads
        # DETERMINISTIC_ATTENTION_BACKEND_CHOICES (and raises for a name outside it) and
        # RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND (and silently turns the radix cache off for a
        # name outside it) before any scheduler process exists. The scheduler process installs it again
        # from the wrapper's __init__, which is where ATTENTION_BACKENDS is actually read.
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
