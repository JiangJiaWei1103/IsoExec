"""vLLM monkey-patches for bitwise-matched rollouts.

Covers the batch-invariance env pins, flash-attention ``num_splits=1``, the two logprob sites and
the temperature-divide skip. Installation is idempotent. The NCCL boundary refuses if the pinned runtime
API cannot apply the required transport policy.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

ISOEXEC_VLLM_ENV = {
    "VLLM_BATCH_INVARIANT": "1",
    "VLLM_USE_AOT_COMPILE": "0",
    # Every engagement site this host certifies lives on the V1 ``GPUModelRunner``: the full-row
    # ``Sampler.compute_logprobs`` hook and the ``sample_tokens`` engagement check. vLLM resolves its
    # V2 runner by default for a dense attention-only architecture (``VllmConfig.use_v2_model_runner``),
    # where neither site is reached; ``install_refusals`` refuses a deployment that still resolves it.
    "VLLM_USE_V2_MODEL_RUNNER": "0",
}

# The pinned runtime writes these transport settings in every worker. Preserve
# the inherited job settings so trainer and engine endpoints negotiate the same
# protocol. Algorithm/channel pins are removed separately because each original
# communicator receives its own channel bounds.
_VLLM_NCCL_TRANSPORT_OVERRIDES = (
    "NCCL_LAUNCH_MODE",
    "NCCL_COLLNET_ENABLE",
    "NCCL_NVLS_ENABLE",
    "NCCL_P2P_NET_DISABLE",
    "NCCL_PROTO",
    "NCCL_NTHREADS",
    "NCCL_SOCKET_NTHREADS",
)


def _without_nccl_overrides(original):
    from functools import wraps

    from .nccl_channels import clear_process_pins

    @wraps(original)
    def wrapped(*args, **kwargs):
        inherited = {name: os.environ.get(name) for name in _VLLM_NCCL_TRANSPORT_OVERRIDES}
        try:
            return original(*args, **kwargs)
        finally:
            for name, value in inherited.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            clear_process_pins()

    wrapped._isoexec_orig = original
    return wrapped


def apply_vllm_isoexec_env(env: dict | None = None) -> dict:
    from .nccl_channels import clear_process_pins

    target = os.environ if env is None else env
    to_set = dict(ISOEXEC_VLLM_ENV)
    clear_process_pins(target)
    for k, v in to_set.items():
        target[k] = v
    logger.info("[isoexec] set vLLM batch-invariant env: %s", to_set)
    return dict(to_set)


def neutralize_vllm_nccl_channel_pin() -> bool:
    """Remove vLLM's process pins and cap its original communicators individually.

    Installed before the first group. PIK owns every order-sensitive forward
    reduction; NCCL is transport here. A process-wide algorithm pin can disagree
    with the trainer joining a later weight-transfer group and deadlock its warmup.
    """
    from ...checks import Refusal
    from ...ops.collectives.nccl_identity import (
        engine_channel_cap,
        engine_channel_pin_neutralized,
    )
    from .nccl_channels import install_engine_channel_policy

    if not engine_channel_pin_neutralized():
        return False
    try:
        import vllm.model_executor.layers.batch_invariant as _bi
    except ImportError as error:
        raise Refusal("vllm.batch_invariant: required NCCL environment boundary is unavailable") from error
    cap = engine_channel_cap()
    if cap not in ("8", "16"):
        raise Refusal(f"ISOEXEC_ENGINE_NCCL_MAX_NCHANNELS: certified ceilings are 8 and 16, got {cap!r}")
    install_engine_channel_policy(int(cap))
    if getattr(_bi, "_isoexec_channel_pin_neutralized", False):
        return True
    _bi.override_envs_for_invariance = _without_nccl_overrides(_bi.override_envs_for_invariance)
    _bi._isoexec_channel_pin_neutralized = True
    logger.info("[isoexec] original engine NCCL communicators configured with bounds 1/%s", cap)
    return True


def apply_flash_num_splits_patch() -> bool:
    try:
        import vllm.v1.attention.backends.flash_attn as _fa
    except Exception as e:
        logger.warning("[isoexec] flash num_splits patch: cannot import flash_attn backend: %s", e)
        return False
    if getattr(_fa, "_isoexec_num_splits_patched", False):
        return True
    _orig = _fa.flash_attn_varlen_func

    def _wrapped(*args, **kwargs):
        if os.environ.get("VLLM_BATCH_INVARIANT") == "1" and "num_splits" not in kwargs:
            kwargs["num_splits"] = 1
        return _orig(*args, **kwargs)

    _wrapped._isoexec_orig = _orig
    _fa.flash_attn_varlen_func = _wrapped
    _fa._isoexec_num_splits_patched = True
    logger.info("[isoexec] patched flash_attn_varlen_func -> num_splits=1 (main decode path, batch-invariant)")
    print("[ISOEXEC-ATTN] flash_attn_varlen_func pinned to num_splits=1 (decode==prefill fix)", flush=True)
    return True


def _isoexec_engine_arg_overrides() -> dict:
    return {
        "enforce_eager": True,
        "enable_prefix_caching": False,
    }


def patch_vllm_logprobs_batch_invariant() -> bool:
    """Rebind the **Model Runner V2** token-logprob kernel to the trainer's aten formulation.

    INERT on the V1 runner, which every composition resolves because ``ISOEXEC_VLLM_ENV`` pins
    ``VLLM_USE_V2_MODEL_RUNNER=0`` and ``install_refusals`` refuses a V2 resolution; kept only so a
    future flip to V2 does not silently reopen the divergence. The live V1 site is
    :func:`patch_vllm_sampler_logprobs_rowinv`; never attest an engine logprob impl off this return.
    """
    try:
        import torch
        import vllm.v1.worker.gpu.sample.logprob as _lp
    except Exception as e:
        logger.warning("[isoexec] cannot patch vLLM logprob kernel: %s", e)
        return False
    if getattr(_lp, "_isoexec_logprob_patched", False):
        return True

    # Lazy import, fail-to-incumbent: a missing module leaves the aten-order path in charge.
    try:
        # Through the module at call time, like the V1 full-row hook below.
        from isoexec.ops.logprobs import integration as _rowinv_module_sampled

        def _rowinv_sampled_logprobs(*args, **kwargs):
            return _rowinv_module_sampled.sampled_logprobs(*args, **kwargs)

        _rowinv_available = True
    except ImportError as _rowinv_import_error:
        _err = repr(_rowinv_import_error)
        _rowinv_available = False
        logger.error("[isoexec] logprobs provider import failed; engine keeps the incumbent: %s", _err)
        print(
            f"[ISOEXEC-ROWINV-LOGPROB] REFUSED: module import failed; engine keeps the incumbent ({_err})",
            flush=True,
        )

        def _rowinv_sampled_logprobs(*args, **kwargs):  # type: ignore[misc]  # pragma: no cover
            return None

    def _reference_compute_token_logprobs(logits, token_ids):

        token_ids = token_ids.to(torch.int64)
        x = logits.to(torch.float32)
        x = x - torch.amax(x, dim=-1, keepdim=True)
        lse = x.exp().sum(-1, keepdim=True).float().log()
        logprobs = x - lse
        return logprobs.gather(-1, token_ids)

    def _batch_invariant_compute_token_logprobs(logits, token_ids):
        # the SM90 chain first, incumbent on DECLINE (None). The engine receives an already-gathered full
        # [N, V] row, so it passes group=None and computes all G leaves locally while the trainer
        # hands in its TP shard; leaf boundaries depend only on G, so the bits agree.
        if _rowinv_available:
            got = _rowinv_sampled_logprobs(
                logits,
                token_ids,
                vocab_start_index=0,
                vocab_end_index=logits.shape[-1],
                group=None,
                # The dtype the row arrives in, before the incumbent's fp32 widening.
                src_dtype=logits.dtype,
                reference=lambda: _reference_compute_token_logprobs(logits, token_ids),
            )
            if got is not None:
                return got
        return _reference_compute_token_logprobs(logits, token_ids)

    _lp.compute_token_logprobs = _batch_invariant_compute_token_logprobs
    _lp._isoexec_logprob_patched = True
    logger.info("[isoexec] patched V2-runner compute_token_logprobs (INERT on the V1 runner)")
    print(
        "[ISOEXEC-ENGINE] patched vLLM V2-runner compute_token_logprobs -> aten log_softmax. "
        "NOTE: this module belongs to Model Runner V2 and is NEVER CALLED by the V1 GPUModelRunner "
        "that this host pins (VLLM_USE_V2_MODEL_RUNNER=0; a V2 resolution is refused at install); kept "
        "for a future V2 flip only. The V1 logprob producer is Sampler.compute_logprobs -- see "
        "patch_vllm_sampler_logprobs_rowinv.",
        flush=True,
    )
    return True


#: Census of the V1 ``Sampler.compute_logprobs`` hook: where calls go, not whether the chain engaged.
#: Engagement truth stays with ``ops/logprobs/logprobs_sm90/integration.stats()``.
_CL_STATE = {"calls": 0, "rowinv_owned": 0, "incumbent": 0, "reported": 0}


def sampler_logprobs_census() -> dict:
    return dict(_CL_STATE)


def _cl_report() -> None:
    n = _CL_STATE["calls"]
    if n < 1 or (n & (n - 1)) != 0 or n == _CL_STATE["reported"]:
        return
    _CL_STATE["reported"] = n
    print(
        f"[ISOEXEC-SAMPLER-LOGPROBS] pid={os.getpid()} V1 Sampler.compute_logprobs hook: "
        f"calls={n} rowinv_owned={_CL_STATE['rowinv_owned']} incumbent={_CL_STATE['incumbent']}",
        flush=True,
    )


def sampler_logprobs_hook_state() -> dict:
    """Live evidence for the engine attestation, read off the ``Sampler`` class itself.

    Never attest off "a patch function returned True": the V2 patch installs but never executes.
    """
    state = {"v1_hook_installed": False, "v1_hook_calls": 0, "rowinv_available": False, "error": ""}
    try:
        from vllm.v1.sample.sampler import Sampler

        raw = Sampler.__dict__.get("compute_logprobs")
        if isinstance(raw, staticmethod):
            raw = raw.__func__
        state["v1_hook_installed"] = bool(getattr(raw, "_isoexec_rowinv_full_row_hook", False))
        state["v1_hook_calls"] = int(_CL_STATE["calls"])
    except Exception as e:  # noqa: BLE001 -- no vllm means no evidence, and the record says so
        state["error"] = repr(e)
    try:
        from isoexec.ops.logprobs import integration  # noqa: F401

        state["rowinv_available"] = True
    except Exception as e:  # noqa: BLE001
        state["error"] = (state["error"] + "; " if state["error"] else "") + repr(e)
    return state


def _make_vllm_sampler_compute_logprobs(
    original,
    rowinv_full_logprobs,
    prepare_logits,
    temperature_tensor,
):
    """Build the V1 sampler wrapper from injected, vLLM-free callables."""

    from functools import wraps

    # Do not inherit arbitrary installer markers from ``original``. In
    # particular, a pre-existing debug wrapper carries ``_isoexec_debug_region``;
    # copying it would make the outer log-softmax trace wrapper treat this new
    # rowinv wrapper as already wrapped and skip the live scoring seam.
    @wraps(original, updated=())
    def wrapped(logits):
        _CL_STATE["calls"] += 1
        got = rowinv_full_logprobs(
            logits,
            # The dtype the row arrives in, before any fp32 widening.
            src_dtype=logits.dtype,
            reference=lambda: original(prepare_logits(logits)),
            temperature=temperature_tensor(),
        )
        if got is not None:
            _CL_STATE["rowinv_owned"] += 1
            _cl_report()
            return got

        _CL_STATE["incumbent"] += 1
        _cl_report()
        return original(prepare_logits(logits))

    wrapped._isoexec_rowinv_full_row_hook = True
    wrapped._isoexec_orig = original
    return wrapped


def _install_vllm_sampler_compute_logprobs(
    sampler_cls,
    rowinv_full_logprobs,
    prepare_logits,
    temperature_tensor,
) -> bool:
    """Install the injected wrapper while retaining staticmethod/idempotence semantics."""

    descriptor = sampler_cls.__dict__.get("compute_logprobs")
    raw = descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
    if raw is None:
        return False
    if getattr(raw, "_isoexec_rowinv_full_row_hook", False):
        return True
    wrapped = _make_vllm_sampler_compute_logprobs(
        raw,
        rowinv_full_logprobs,
        prepare_logits,
        temperature_tensor,
    )
    wrapped._isoexec_orig = raw
    sampler_cls.compute_logprobs = staticmethod(wrapped)
    return True


def patch_vllm_sampler_logprobs_rowinv() -> bool:
    """Hook the V1 runner's actual logprob producer: ``Sampler.compute_logprobs``.

    This single site produces both sampled-token and prompt logprobs. Unlike the V2 site's
    gather-only contract it must return the FULL fp32 row (``gather_logprobs`` needs it for top-k
    and ranks), so it routes through ``ops.logprobs.full_logprobs``. Installed
    unconditionally; a failed import or a DECLINE falls back to the incumbent with bits unchanged.
    """
    try:
        from vllm.v1.sample.sampler import Sampler
    except Exception as e:
        logger.warning("[isoexec] cannot hook V1 Sampler.compute_logprobs: %s", e)
        return False
    descriptor = Sampler.__dict__.get("compute_logprobs")
    raw = descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
    if raw is None:
        logger.warning("[isoexec] V1 Sampler has no compute_logprobs; hook not installed")
        return False
    if getattr(raw, "_isoexec_rowinv_full_row_hook", False):
        return True
    try:
        # Resolved through the MODULE at call time, never captured by value: a by-value capture of an
        # entry point that was rebound after this hook installed left the engine's producer on the
        # wrong chain in production. Nothing rebinds these names now, but the hook is installed at
        # worker import and the lookup costs one attribute access.
        from isoexec.ops.logprobs import integration as _rowinv_module
    except ImportError as e:
        logger.error("[isoexec] logprobs provider import failed; V1 sampler hook not installed: %r", e)
        print(
            f"[ISOEXEC-ROWINV-LOGPROB] V1 sampler hook REFUSED: import failed ({e!r}); "
            "the engine keeps the incumbent and the census stays served=0, which the engagement "
            "boundary refuses",
            flush=True,
        )
        return False
    from .scoring_temperature import prepare_logits, temperature_tensor

    installed = _install_vllm_sampler_compute_logprobs(
        Sampler,
        lambda logits, **kwargs: _rowinv_module.full_logprobs(logits, **kwargs),
        prepare_logits,
        temperature_tensor,
    )
    if not installed:
        logger.warning("[isoexec] V1 Sampler has no compute_logprobs; hook not installed")
        return False
    logger.info("[isoexec] hooked V1 Sampler.compute_logprobs -> rowinv full-row leaf tree")
    print(
        "[ISOEXEC-ROWINV-LOGPROB] V1 Sampler.compute_logprobs HOOKED (full-row leaf-tree "
        "denominator; sampled and prompt logprobs both flow through this site). A hook installed "
        "is not a hook engaged: judge by served>0 in the rowinv census.",
        flush=True,
    )
    return True


def patch_vllm_cumem_sleep() -> bool:
    """Release the sleep-mode pool's CACHED blocks while they are still mapped.

    vLLM 0.28's ``CuMemAllocator.sleep`` unmaps every allocation of its MemPool and only THEN runs
    ``gc.collect(); torch.cuda.empty_cache()``. A block the caching allocator still holds in that pool
    (a tensor built and freed inside the pool: a kernel self-check that raised, a declined arena, loader
    scratch) is released by that late ``empty_cache`` -- through ``_python_free_callback``, which on CUDA
    hands the C extension the handle of an allocation ``sleep`` has already unmapped (only ROCm is
    special-cased there). ``cuMemUnmap`` answers CUDA_ERROR_INVALID_VALUE; the extension prints it and
    keeps it in its sticky error slot, because the free callback is not a Python entry point; the NEXT
    Python entry point raises it. So the engine dies two minutes later, in the first
    ``wake_up(tags=["weights"])`` -> ``create_and_map``, with "CUDA Error: invalid argument at
    cumem_allocator.cpp" -- an error that did not happen there. (Campaign cases C15-a01 and C16-a01: the
    error line is printed AT the sleep, the exception is raised at the wake; every passing colocated run
    had no cached pool block at its sleep.)

    Emptying the cache BEFORE the unmap releases those blocks the ordinary way, while mapped, so the late
    ``empty_cache`` finds nothing of the pool. No live tensor moves: numerics are untouched. Refuses
    (stock behaviour, one line) when the allocator surface is not the one this was written against.
    """
    try:
        import inspect

        import torch
        from vllm.device_allocator.cumem import CuMemAllocator
    except Exception as e:
        logger.warning("[isoexec] cannot patch vLLM cumem sleep: %s", e)
        return False
    if getattr(CuMemAllocator.sleep, "_isoexec_cumem_sleep", False):
        return True
    params = list(inspect.signature(CuMemAllocator.sleep).parameters)
    if params != ["self", "offload_tags"] or not hasattr(CuMemAllocator, "_python_free_callback"):
        print(
            f"[ISOEXEC-CUMEM-SLEEP] NOT INSTALLED: CuMemAllocator.sleep{tuple(params)} is not the (self, offload_tags) "
            "surface this patch wraps; stock vLLM sleep is kept",
            flush=True,
        )
        return False
    _orig_sleep = CuMemAllocator.sleep

    def sleep(self, offload_tags=None):
        import gc

        table = getattr(self, "pointer_to_data", None)
        before = len(table) if table is not None else -1
        gc.collect()
        torch.cuda.empty_cache()
        released = before - len(table) if table is not None else 0
        if released > 0:
            # The evidence line of the defect: each of these would have been a double unmap after the sleep.
            print(
                f"[ISOEXEC-CUMEM-SLEEP] pid={os.getpid()} released {released} cached pool allocation(s) BEFORE the "
                f"sleep unmap ({before} -> {len(table)} tracked)",
                flush=True,
            )
        return _orig_sleep(self, offload_tags)

    sleep._isoexec_cumem_sleep = True
    CuMemAllocator.sleep = sleep
    return True


_TEMP_STATE = {"all_one": False, "n": -1, "seen": 0, "skipped": 0, "reported": 0}


def _ix_temp_note(all_one: bool, n: int) -> None:
    _TEMP_STATE["all_one"] = bool(all_one)
    _TEMP_STATE["n"] = int(n)


def patch_vllm_sampler_temperature() -> bool:
    """Make ``Sampler.apply_temperature`` the identity when every request temperature is exactly 1.0.

    The host-side mirror decides when to skip; the device tensor is re-checked periodically and a
    disagreement raises rather than silently sampling from untempered logits.
    """
    if os.environ.get("ISOEXEC_SAMPLER_TEMP_SKIP", "1").lower() in ("", "0", "false", "no"):
        print("[ISOEXEC-SAMPLER] temperature-divide skip OFF (ISOEXEC_SAMPLER_TEMP_SKIP)", flush=True)
        return False
    try:
        import numpy as np
        import torch
        from vllm.v1.sample.sampler import Sampler
        from vllm.v1.worker.gpu_input_batch import InputBatch
    except Exception as e:
        logger.warning("[isoexec] cannot patch vLLM sampler temperature: %s", e)
        return False
    if getattr(Sampler, "_isoexec_temp_patched", False):
        return True

    _orig_meta = InputBatch._make_sampling_metadata
    _orig_apply = Sampler.apply_temperature

    def _make_sampling_metadata(self):
        md = _orig_meta(self)
        try:
            n = self.num_reqs
            cpu = self.temperature_cpu[:n]
            _ix_temp_note(bool(n > 0 and np.all(cpu == 1.0)), n)
        except Exception:
            _ix_temp_note(False, -1)
        return md

    def _apply_temperature(logits, temp, all_random):
        st = _TEMP_STATE
        st["seen"] += 1
        skip = st["all_one"] and temp is not None and temp.numel() == st["n"]
        if skip and (st["skipped"] == 0 or st["seen"] % 1024 == 0):
            if not bool(torch.all(temp == 1.0)):
                raise RuntimeError(
                    "[isoexec-sampler] temperature drift: the host mirror said every temperature is "
                    f"1.0 for {st['n']} requests and the device tensor disagrees. Refusing to skip "
                    "the temperature divide rather than silently sample from untempered logits."
                )
        if skip:
            st["skipped"] += 1
            _ix_temp_report()
            return logits
        _ix_temp_report()
        return _orig_apply(logits, temp, all_random)

    InputBatch._make_sampling_metadata = _make_sampling_metadata
    Sampler.apply_temperature = staticmethod(_apply_temperature)
    Sampler._isoexec_temp_patched = True
    logger.info("[isoexec] patched vLLM V1 Sampler.apply_temperature -> identity at temperature 1.0")
    print(
        "[ISOEXEC-SAMPLER] temperature-divide skip INSTALLED "
        "(V1 Sampler.apply_temperature is the identity when every temperature is exactly 1.0; "
        "x/1.0 is bit-preserving, so logits, sampled tokens and logprobs are unchanged)",
        flush=True,
    )
    return True


def _ix_temp_report() -> None:
    st = _TEMP_STATE
    n = st["seen"]
    if n < 1 or (n & (n - 1)) != 0 or n == st["reported"]:
        return
    st["reported"] = n
    print(
        f"[ISOEXEC-SAMPLER] pid={os.getpid()} temperature-divide skipped={st['skipped']}/{n} calls "
        f"(last batch: all_one={st['all_one']} n={st['n']})",
        flush=True,
    )


def isoexec_sampling_constraints() -> dict:
    return {"temperature": 1.0, "logprobs_mode": "raw_logprobs"}
