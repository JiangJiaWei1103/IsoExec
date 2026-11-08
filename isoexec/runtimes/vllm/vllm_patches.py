"""vLLM monkey-patches for bitwise-matched rollouts."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

ISOEXEC_VLLM_ENV = {
    "VLLM_BATCH_INVARIANT": "1",
    "VLLM_USE_AOT_COMPILE": "0",
    # Keep vLLM's v1 model runner: the sampler hooks and the GDN driver patch target it.
    "VLLM_USE_V2_MODEL_RUNNER": "0",
}

# Preserve per-communicator channel settings instead of inheriting process-wide overrides.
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
    """Remove vLLM's process pins and cap its original communicators individually."""
    from ...checks import Refusal
    from ...ops.collectives.nccl_identity import (
        engine_channel_cap,
        engine_channel_pin_neutralized,
    )
    from .nccl_channels import install_engine_channel_policy

    if not engine_channel_pin_neutralized():
        return False
    try:
        import vllm.model_executor.determinism.batch_invariant as _bi
    except ImportError as error:
        raise Refusal(
            "vllm.model_executor.determinism.batch_invariant: required NCCL environment boundary is unavailable"
        ) from error
    override = getattr(_bi, "override_envs_for_invariance", None)
    if not callable(override):
        raise Refusal(
            "vllm.model_executor.determinism.batch_invariant.override_envs_for_invariance: "
            "required NCCL environment boundary is not callable"
        )
    cap = engine_channel_cap()
    if cap not in ("8", "16"):
        raise Refusal(f"ISOEXEC_ENGINE_NCCL_MAX_NCHANNELS: certified ceilings are 8 and 16, got {cap!r}")
    install_engine_channel_policy(int(cap))
    if getattr(_bi, "_isoexec_channel_pin_neutralized", False):
        return True
    _bi.override_envs_for_invariance = _without_nccl_overrides(override)
    _bi._isoexec_channel_pin_neutralized = True
    logger.info("[isoexec] original engine NCCL communicators configured with bounds 1/%s", cap)
    return True


#: Keep sampler routing counters separate from numerical-kernel engagement counters.
_CL_STATE = {"calls": 0, "rowinv_owned": 0, "incumbent": 0, "reported": 0}


def _cl_report() -> None:
    n = _CL_STATE["calls"]
    if n < 1 or (n & (n - 1)) != 0 or n == _CL_STATE["reported"]:
        return
    _CL_STATE["reported"] = n
    print(
        f"[ISOEXEC-SAMPLER-LOGPROBS] pid={os.getpid()} vLLM v1 Sampler.compute_logprobs hook: "
        f"calls={n} rowinv_owned={_CL_STATE['rowinv_owned']} incumbent={_CL_STATE['incumbent']}",
        flush=True,
    )


def _make_vllm_sampler_compute_logprobs(
    original,
    rowinv_full_logprobs,
    prepare_logits,
    temperature_tensor,
):
    """Build the vLLM v1 sampler wrapper from injected, vLLM-free callables."""

    from functools import wraps

    # Copy function metadata without inheriting unrelated installer markers.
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
    sampler_cls.compute_logprobs = staticmethod(wrapped)
    return True


def patch_vllm_sampler_logprobs_rowinv() -> bool:
    """Install the fixed-recipe logprob producer on the vLLM v1 sampler."""
    try:
        from vllm.v1.sample.sampler import Sampler
    except Exception as e:
        logger.warning("[isoexec] cannot hook vLLM v1 Sampler.compute_logprobs: %s", e)
        return False
    descriptor = Sampler.__dict__.get("compute_logprobs")
    raw = descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
    if raw is None:
        logger.warning("[isoexec] vLLM v1 Sampler has no compute_logprobs; hook not installed")
        return False
    if getattr(raw, "_isoexec_rowinv_full_row_hook", False):
        return True
    try:
        # Resolve the provider at call time so the sampler follows the live adapter.
        from isoexec.ops.logprobs import integration as _rowinv_module
    except ImportError as e:
        logger.error("[isoexec] logprobs provider import failed; vLLM v1 sampler hook not installed: %r", e)
        print(
            f"[ISOEXEC-ROWINV-LOGPROB] vLLM v1 sampler hook REFUSED: import failed ({e!r}); "
            "the engine keeps vLLM's own logprobs and the rowinv census stays served=0",
            flush=True,
        )
        return False
    from .scoring_temperature import prepare_logits, temperature_tensor

    def _rowinv_full_logprobs(*args, **kwargs):
        return _rowinv_module.full_logprobs(*args, **kwargs)

    installed = _install_vllm_sampler_compute_logprobs(
        Sampler,
        _rowinv_full_logprobs,
        prepare_logits,
        temperature_tensor,
    )
    if not installed:
        logger.warning("[isoexec] vLLM v1 Sampler has no compute_logprobs; hook not installed")
        return False
    logger.info("[isoexec] hooked vLLM v1 Sampler.compute_logprobs -> rowinv full-row leaf tree")
    print(
        "[ISOEXEC-ROWINV-LOGPROB] vLLM v1 Sampler.compute_logprobs HOOKED (full-row leaf-tree "
        "denominator; sampled and prompt logprobs both flow through this site). A hook installed "
        "is not a hook engaged: judge by served>0 in the rowinv census.",
        flush=True,
    )
    return True


_FULL_ROW_STATE = {"calls": 0, "rows": 0, "fallback": 0, "reported": 0}


def _full_row_report() -> None:
    n = _FULL_ROW_STATE["rows"] + _FULL_ROW_STATE["fallback"]
    if n < 1 or (n & (n - 1)) != 0 or n == _FULL_ROW_STATE["reported"]:
        return
    _FULL_ROW_STATE["reported"] = n
    print(
        f"[ISOEXEC-FULL-ROWS] pid={os.getpid()} complete-vocabulary rows kept as float32 arrays: "
        f"rows={_FULL_ROW_STATE['rows']} fallback={_FULL_ROW_STATE['fallback']}",
        flush=True,
    )


def _make_full_vocabulary_logprobs_update(original, make_row):
    """Build the output-processor wrapper from injected, vLLM-free callables."""

    from functools import wraps

    @wraps(original, updated=())
    def wrapped(self, logprobs_lists):
        # Only a complete-vocabulary request without detokenization has a compact form. Every other
        # request, including one that asks for decoded tokens or flat containers, keeps vLLM's own.
        if self.num_logprobs != -1 or self.tokenizer is not None or type(self.logprobs) is not list:
            return original(self, logprobs_lists)
        _FULL_ROW_STATE["calls"] += 1
        token_ids_lst, logprobs_lst, ranks_lst, _ = logprobs_lists
        try:
            # Zip over the ranks too, as vLLM does, so both forms take the same number of positions.
            rows = [
                make_row(token_ids_np, logprobs_np)
                for _, logprobs_np, token_ids_np in zip(ranks_lst, logprobs_lst, token_ids_lst)
            ]
        except ValueError as e:
            # Not a sampled-first complete row: vLLM's containers keep whatever was sent, and the
            # packer refuses an incomplete row exactly as it did before this hook existed.
            _FULL_ROW_STATE["fallback"] += 1
            logger.warning("[isoexec] complete-vocabulary row kept in vLLM's own container: %s", e)
            _full_row_report()
            return original(self, logprobs_lists)
        for row in rows:
            # The sampled entry is what vLLM itself accumulates (its first column).
            self.cumulative_logprob += row.sampled_logprob
            self.logprobs.append(row)
        _FULL_ROW_STATE["rows"] += len(rows)
        _full_row_report()

    wrapped._isoexec_full_vocabulary_rows = True
    wrapped._isoexec_orig = original
    return wrapped


def _install_full_vocabulary_logprobs_update(processor_cls, make_row) -> bool:
    """Install the injected wrapper once on the output processor's sample-logprob update."""

    raw = processor_cls.__dict__.get("_update_sample_logprobs")
    if raw is None:
        return False
    if getattr(raw, "_isoexec_full_vocabulary_rows", False):
        return True
    processor_cls._update_sample_logprobs = _make_full_vocabulary_logprobs_update(raw, make_row)
    return True


def patch_vllm_full_vocabulary_logprobs() -> bool:
    """Keep ``logprobs=-1`` rows as float32 arrays in vLLM's output processor.

    The stock processor creates one ``Logprob`` object per vocabulary entry and keeps those
    objects until the response finishes. Compact rows retain the float32 values, and the
    packer writes the same token-ID-ordered payload without creating one object per entry.
    """
    try:
        from vllm.v1.engine.logprobs import LogprobsProcessor
    except Exception as e:
        logger.warning("[isoexec] cannot hook LogprobsProcessor._update_sample_logprobs: %s", e)
        return False
    from isoexec.integrations.full_distribution import full_vocabulary_row

    if not _install_full_vocabulary_logprobs_update(LogprobsProcessor, full_vocabulary_row):
        logger.warning("[isoexec] LogprobsProcessor has no _update_sample_logprobs; hook not installed")
        return False
    return True


def patch_vllm_cumem_sleep() -> bool:
    """Release cached pool blocks before vLLM sleep unmaps their memory."""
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


def patch_vllm_kernel_warmup() -> bool:
    """Skip vLLM's CuTe-DSL MoE-router GEMM warmup for an IsoExec model; other models keep it.

    An IsoExec model routes with its own kernels and builds no vLLM ``GateLinear``, so this warmup
    has nothing to compile. On SM100 vLLM imports the warmup's CuTe-DSL module, and through it
    ``quack``, before it looks for a gate; ``quack`` needs a newer CuTe DSL than the pinned one, so
    the import alone fails engine start. Every other warmup checks for its own layers first.
    """
    try:
        from vllm.model_executor.warmup import kernel_warmup
    except Exception as e:
        logger.warning("[isoexec] cannot patch vLLM kernel warmup: %s", e)
        return False
    original = getattr(kernel_warmup, "_warmup_bf16x3_router_gemm", None)
    if original is None:
        return False
    if getattr(original, "_isoexec_skips_native", False):
        return True

    def _warmup_bf16x3_router_gemm(model, *args, **kwargs):
        from isoexec.runtimes.vllm.model import VllmModel

        if isinstance(model, VllmModel):
            return None
        return original(model, *args, **kwargs)

    _warmup_bf16x3_router_gemm._isoexec_skips_native = True  # type: ignore[attr-defined]
    kernel_warmup._warmup_bf16x3_router_gemm = _warmup_bf16x3_router_gemm
    return True


def patch_vllm_shm_dequeue() -> bool:
    """Copy out-of-band buffers out of a vLLM shared-memory ring slot before releasing it.

    vLLM 0.30 unpickles worker responses over memoryviews of the slot. NumPy arrays, such as
    logprobs=-1 rows, keep aliasing it; once the ring wraps the worker overwrites them while the
    engine core may still be sending them to the API server. vLLM #61000 (0.32) copies them itself.
    """
    try:
        import inspect
        import pickle

        from vllm.distributed.device_communicators import shm_broadcast
    except Exception as e:
        logger.warning("[isoexec] cannot patch vLLM MessageQueue.dequeue: %s", e)
        return False
    queue = shm_broadcast.MessageQueue
    if getattr(queue.dequeue, "_isoexec_shm_dequeue", False):
        return True
    source = inspect.getsource(queue.dequeue)
    if "bytearray(buffer)" in source:
        return True
    params = list(inspect.signature(queue.dequeue).parameters)
    if params != ["self", "timeout", "indefinite"] or "all_buffers.append(buf[buf_offset:offset])" not in source:
        print(
            f"[ISOEXEC-SHM-DEQUEUE] NOT INSTALLED: MessageQueue.dequeue{tuple(params)} is not the vLLM 0.30 "
            "body this patch replaces; stock dequeue is kept",
            flush=True,
        )
        return False
    original = queue.dequeue
    from_bytes_big = shm_broadcast.from_bytes_big

    def dequeue(self, timeout=None, indefinite=False):
        if not self._is_local_reader:
            return original(self, timeout, indefinite)
        with self.acquire_read(timeout, indefinite) as buf:
            overflow = buf[0] == 1
            if not overflow:
                offset = 3
                buffers = []
                for index in range(from_bytes_big(buf[1:offset])):
                    start = offset + 4
                    offset = start + from_bytes_big(buf[offset:start])
                    # Out-of-band arrays may outlive this reusable ring slot.
                    buffers.append(buf[start:offset] if index == 0 else bytearray(buf[start:offset]))
                obj = pickle.loads(buffers[0], buffers=buffers[1:])
        if overflow:
            obj = queue.recv(self.local_socket, timeout)
        return obj

    dequeue._isoexec_shm_dequeue = True
    queue.dequeue = dequeue
    return True


_TEMP_STATE = {"all_one": False, "n": -1, "seen": 0, "skipped": 0, "reported": 0}


def _ix_temp_note(all_one: bool, n: int) -> None:
    _TEMP_STATE["all_one"] = bool(all_one)
    _TEMP_STATE["n"] = int(n)


def patch_vllm_sampler_temperature() -> bool:
    """Make `Sampler.apply_temperature` the identity when every request temperature is exactly 1.0."""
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
    logger.info("[isoexec] patched vLLM v1 Sampler.apply_temperature -> identity at temperature 1.0")
    print(
        "[ISOEXEC-SAMPLER] temperature-divide skip INSTALLED "
        "(vLLM v1 Sampler.apply_temperature is the identity when every temperature is exactly 1.0; "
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


