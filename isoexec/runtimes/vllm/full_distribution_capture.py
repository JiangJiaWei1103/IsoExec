"""Bounded process-local owner for exact vLLM full-distribution evidence.

``GPUModelRunner.sample_tokens`` opens an engine-derived request/position
context. ``Sampler.compute_logprobs`` submits the actual fp32 ``[N, V]`` rows
into that context, and the outer wrapper then binds vLLM's final emitted token
ids and sampled-logprob scalars.

Only control-plane calls raise capture errors. Hot-path instrumentation poisons
on anomalies and returns normally, so a failed diagnostic cannot replace or
abort an otherwise valid inference result. Producer exceptions still propagate.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import threading
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import Enum

import torch

from ...checks.full_distribution import WeightIdentity
from ...checks.full_distribution_transaction import (
    ChunkReceipt,
    Disposition,
    EngineManifest,
    EngineOccurrence,
    EngineRowChunk,
    ReleaseAcknowledgement,
    RequestLedger,
    RowDisposition,
    RowOccurrence,
    SealedManifest,
    TransactionKey,
    WorkerReleaseProof,
)

logger = logging.getLogger(__name__)

_U32_MASK = (1 << 32) - 1
_PID_PROVIDER: Callable[[], int] = os.getpid
_PROCESS_PID = _PID_PROVIDER()
_PROCESS_INCARNATION = f"{_PROCESS_PID}:{uuid.uuid4().hex}"
_GENERATION = 0
_RETIRED_TRANSACTION_IDS: deque[str] = deque(maxlen=1024)
_RETIRED_FAILURES: deque[tuple[TransactionKey, str]] = deque(maxlen=1024)
_LAST_SUCCESS: VllmCaptureResult | None = None

# The installer and begin-time attestation share these spellings.
MODEL_RUNNER_HOOK_MARKER = "_isoexec_full_distribution_sample_tokens_context"
SAMPLER_HOOK_MARKER = "_isoexec_rowinv_full_row_hook"


class VllmCaptureError(RuntimeError):
    """A control-plane operation cannot produce exact capture evidence."""


class VllmCaptureState(str, Enum):
    CAPTURING = "capturing"
    FROZEN = "frozen"
    SEALED = "sealed"
    POISONED = "poisoned"
    ABORTED = "aborted"
    RELEASED = "released"


@dataclass(frozen=True)
class VllmCaptureHandle:
    key: TransactionKey
    _nonce: object

    @property
    def transaction_id(self) -> str:
        return self.key.transaction_id

    @property
    def process_incarnation(self) -> str:
        return self.key.process_incarnation

    @property
    def generation(self) -> int:
        return self.key.generation


@dataclass(frozen=True)
class VllmCaptureResult:
    """Successful worker cleanup proof; raw rows are no longer retained."""

    proof: WorkerReleaseProof

    @property
    def key(self) -> TransactionKey:
        return self.proof.key

    @property
    def engine_manifest(self) -> EngineManifest:
        return self.proof.sealed_manifest.engine_manifest

    @property
    def sealed_manifest(self) -> SealedManifest:
        return self.proof.sealed_manifest

    @property
    def acknowledgements(self) -> tuple[ReleaseAcknowledgement, ...]:
        return self.proof.acknowledgements

    @property
    def transaction_id(self) -> str:
        return self.key.transaction_id


@dataclass(frozen=True)
class _StepRow:
    occurrence: RowOccurrence
    discarded: bool


@dataclass
class _StepContext:
    transaction_nonce: object
    call_index: int
    req_ids: tuple[str, ...]
    rows: tuple[_StepRow, ...]
    consumed: bool = False
    output_bound: bool = False


@dataclass(frozen=True)
class _SampleLease:
    transaction_nonce: object
    context: _StepContext
    token: Token


@dataclass
class _StoredRow:
    occurrence: RowOccurrence
    row: torch.Tensor
    sampled_token_id: int | None = None
    sampled_logprob_bits: int | None = None
    exported_chunk_index: int | None = None


@dataclass
class _RequestState:
    request_object: object
    token_ids: list[int]


@dataclass(frozen=True)
class _Export:
    chunk: EngineRowChunk
    row_bytes: int


Observer = Callable[[torch.Tensor, torch.Tensor | None, tuple[object, ...]], None]
TerminalFailure = Callable[[str], None]


class _Transaction:
    def __init__(
        self,
        key: TransactionKey,
        nonce: object,
        *,
        weight: WeightIdentity | None,
        temperature_fp32_bits: int | None,
        expected_rows: int,
        expected_vocab: int,
        expected_token_ids: int,
        max_rows: int,
        max_vocab: int,
        max_token_ids: int,
        max_bytes: int,
        legacy_contexts: tuple[object, ...] | None = None,
        observer: Observer | None = None,
        terminal_failure: TerminalFailure | None = None,
    ) -> None:
        self.key = key
        self.nonce = nonce
        self.weight = weight
        self.temperature_fp32_bits = temperature_fp32_bits
        self.expected_rows = expected_rows
        self.expected_vocab = expected_vocab
        self.expected_token_ids = expected_token_ids
        self.max_rows = max_rows
        self.max_vocab = max_vocab
        self.max_token_ids = max_token_ids
        self.max_bytes = max_bytes
        self.state = VllmCaptureState.CAPTURING
        self.failure_reason: str | None = None
        self.failure_reported = False
        self.runner: object | None = None
        self.open_contexts = 0
        self.calls: list[_StepContext] = []
        self.requests: dict[str, _RequestState] = {}
        self.seen_positions: set[RowOccurrence] = set()
        self.rows: dict[RowOccurrence, _StoredRow] = {}
        self.token_ids_stored = 0
        self.row_bytes = 0
        self.engine_manifest: EngineManifest | None = None
        self.sealed_manifest: SealedManifest | None = None
        self.next_chunk_index = 0
        self.exports: dict[int, _Export] = {}
        self.acknowledgements: list[ReleaseAcknowledgement] = []
        self.legacy_contexts = legacy_contexts
        self.observer = observer
        self.terminal_failure = terminal_failure

    @property
    def legacy(self) -> bool:
        return self.legacy_contexts is not None or self.observer is not None

    @property
    def retained_bytes(self) -> int:
        return self.row_bytes + self.token_ids_stored * 4


_LOCK = threading.RLock()
_SLOT: _Transaction | None = None
_SAMPLE_CONTEXT: ContextVar[_StepContext | None] = ContextVar(
    "isoexec_vllm_full_distribution_sample_context", default=None
)


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"vllm full-distribution {name} must be a positive integer")
    return value


def _nonempty_string(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"vllm full-distribution {name} must be a non-empty string")
    return value


def temperature_fp32_bits(value: float | torch.Tensor | None) -> int:
    """Return exact fp32 divisor bits; ``None`` spells fp32 ``1.0``."""

    if value is None:
        return 0x3F800000
    if isinstance(value, torch.Tensor):
        if value.dtype is not torch.float32 or value.numel() != 1:
            raise VllmCaptureError(
                "vllm full-distribution temperature must be one fp32 scalar "
                f"(got dtype={value.dtype}, shape={tuple(value.shape)})"
            )
        bits = int(value.detach().reshape(1).view(torch.int32)[0].item()) & _U32_MASK
    else:
        scalar = torch.tensor(float(value), dtype=torch.float32)
        bits = int(scalar.view(torch.int32).item()) & _U32_MASK
    decoded = struct.unpack("!f", struct.pack("!I", bits))[0]
    if not math.isfinite(decoded) or decoded <= 0.0:
        raise VllmCaptureError(
            f"vllm full-distribution temperature bits 0x{bits:08x} do not encode a finite positive divisor"
        )
    return bits


def _row_fp32_bits(row: torch.Tensor, token_id: int) -> int:
    return int(row.view(torch.int32)[token_id].item()) & _U32_MASK


def _matrix_fp32_bits(values: object, row: int, column: int) -> int:
    """Read one reported scalar without accepting a Python-float transport."""

    if isinstance(values, torch.Tensor):
        if values.dtype is not torch.float32 or values.ndim != 2:
            raise VllmCaptureError("ModelRunnerOutput sampled logprobs must be a rank-2 fp32 tensor")
        return int(values[row, column].view(torch.int32).item()) & _U32_MASK

    import numpy as np

    if not isinstance(values, np.ndarray) or values.dtype != np.float32 or values.ndim != 2:
        raise VllmCaptureError("ModelRunnerOutput sampled logprobs must be a rank-2 fp32 ndarray")
    return int(values[row, column].view(np.uint32))


def _has_marker(value: object, marker: str) -> bool:
    seen: set[int] = set()
    while value is not None and id(value) not in seen:
        seen.add(id(value))
        if bool(getattr(value, marker, False)):
            return True
        value = getattr(value, "__wrapped__", None)
    return False


def _check_runtime_ready() -> None:
    """Require the exact pinned vLLM and both installed live hooks."""

    import vllm
    from vllm.v1.sample.sampler import Sampler
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from .compat import VALIDATED_VLLM_VERSION

    running = getattr(vllm, "__version__", None)
    if running != VALIDATED_VLLM_VERSION:
        raise VllmCaptureError(
            "vllm full-distribution capture requires the validated vLLM version "
            f"{VALIDATED_VLLM_VERSION!r}; running={running!r}"
        )
    if not _has_marker(getattr(GPUModelRunner, "sample_tokens", None), MODEL_RUNNER_HOOK_MARKER):
        raise VllmCaptureError("vllm full-distribution sample_tokens hook is not installed")
    descriptor = Sampler.__dict__.get("compute_logprobs")
    compute_logprobs = descriptor.__func__ if isinstance(descriptor, staticmethod) else descriptor
    if not _has_marker(compute_logprobs, SAMPLER_HOOK_MARKER):
        raise VllmCaptureError("vllm full-distribution rowinv sampler hook is not installed")


# Tests replace this private callable; production has no bypass argument.
_RUNTIME_READY_CHECK: Callable[[], None] = _check_runtime_ready


def _refresh_after_fork_locked() -> None:
    """Discard inherited process-local state before a child begins capture."""

    global _GENERATION, _LAST_SUCCESS, _PROCESS_INCARNATION, _PROCESS_PID, _SLOT
    pid = _PID_PROVIDER()
    if pid == _PROCESS_PID:
        return
    _PROCESS_PID = pid
    _PROCESS_INCARNATION = f"{pid}:{uuid.uuid4().hex}"
    _GENERATION = 0
    _LAST_SUCCESS = None
    _SLOT = None
    _RETIRED_TRANSACTION_IDS.clear()
    _RETIRED_FAILURES.clear()
    _SAMPLE_CONTEXT.set(None)


def begin_capture(
    transaction_id: str,
    weight: WeightIdentity,
    *,
    score_temperature: float | torch.Tensor | None,
    expected_rows: int,
    expected_vocab: int,
    expected_token_ids: int,
    max_rows: int,
    max_vocab: int,
    max_token_ids: int,
    max_bytes: int,
) -> VllmCaptureHandle:
    """Occupy the worker slot after preflight and pinned-runtime admission."""

    _nonempty_string("transaction_id", transaction_id)
    if not isinstance(weight, WeightIdentity):
        raise TypeError("vllm full-distribution weight must be a WeightIdentity")
    expected_rows = _positive_int("expected_rows", expected_rows)
    expected_vocab = _positive_int("expected_vocab", expected_vocab)
    expected_token_ids = _positive_int("expected_token_ids", expected_token_ids)
    max_rows = _positive_int("max_rows", max_rows)
    max_vocab = _positive_int("max_vocab", max_vocab)
    max_token_ids = _positive_int("max_token_ids", max_token_ids)
    max_bytes = _positive_int("max_bytes", max_bytes)
    if expected_rows > max_rows:
        raise VllmCaptureError(f"vllm full-distribution expected_rows={expected_rows} exceeds max_rows={max_rows}")
    if expected_vocab > max_vocab:
        raise VllmCaptureError(f"vllm full-distribution expected_vocab={expected_vocab} exceeds max_vocab={max_vocab}")
    if expected_token_ids > max_token_ids:
        raise VllmCaptureError(
            f"vllm full-distribution expected_token_ids={expected_token_ids} exceeds max_token_ids={max_token_ids}"
        )
    preflight_bytes = expected_rows * expected_vocab * 4 + expected_token_ids * 4
    if preflight_bytes > max_bytes:
        raise VllmCaptureError(
            f"vllm full-distribution preflight bytes={preflight_bytes} exceeds max_bytes={max_bytes}"
        )
    bits = temperature_fp32_bits(score_temperature)
    _RUNTIME_READY_CHECK()

    with _LOCK:
        global _GENERATION, _LAST_SUCCESS, _SLOT
        _refresh_after_fork_locked()
        if _SLOT is not None:
            raise VllmCaptureError(
                "vllm full-distribution slot already owns transaction "
                f"{_SLOT.key.transaction_id!r} generation={_SLOT.key.generation}"
            )
        if transaction_id in _RETIRED_TRANSACTION_IDS:
            raise VllmCaptureError(f"vllm full-distribution transaction_id={transaction_id!r} was already retired")
        _LAST_SUCCESS = None
        _GENERATION += 1
        key = TransactionKey(transaction_id, _PROCESS_INCARNATION, _GENERATION)
        nonce = object()
        _SLOT = _Transaction(
            key,
            nonce,
            weight=weight,
            temperature_fp32_bits=bits,
            expected_rows=expected_rows,
            expected_vocab=expected_vocab,
            expected_token_ids=expected_token_ids,
            max_rows=max_rows,
            max_vocab=max_vocab,
            max_token_ids=max_token_ids,
            max_bytes=max_bytes,
        )
        return VllmCaptureHandle(key, nonce)


def _begin_legacy_capture(
    row_contexts: Sequence[object],
    observer: Observer,
    terminal_failure: TerminalFailure,
) -> VllmCaptureHandle:
    """Compatibility bridge over the same slot for one bare sampler call."""

    contexts = tuple(row_contexts)
    if not contexts:
        raise ValueError("vLLM full-logprob capture requires at least one row context")
    if not callable(observer) or not callable(terminal_failure):
        raise TypeError("vLLM full-logprob capture requires callable observer and terminal_failure")
    with _LOCK:
        global _GENERATION, _LAST_SUCCESS, _SLOT
        _refresh_after_fork_locked()
        if _SLOT is not None:
            raise RuntimeError("vLLM full-logprob capture is already armed")
        _LAST_SUCCESS = None
        _GENERATION += 1
        nonce = object()
        key = TransactionKey(f"legacy:{id(nonce)}", _PROCESS_INCARNATION, _GENERATION)
        _SLOT = _Transaction(
            key,
            nonce,
            weight=None,
            temperature_fp32_bits=None,
            expected_rows=len(contexts),
            expected_vocab=(1 << 31) - 1,
            expected_token_ids=1,
            max_rows=len(contexts),
            max_vocab=(1 << 31) - 1,
            max_token_ids=1,
            max_bytes=(1 << 63) - 1,
            legacy_contexts=contexts,
            observer=observer,
            terminal_failure=terminal_failure,
        )
        return VllmCaptureHandle(key, nonce)


def active_transaction_id() -> str | None:
    with _LOCK:
        _refresh_after_fork_locked()
        return None if _SLOT is None else _SLOT.key.transaction_id


def capture_mode() -> VllmCaptureState | None:
    """Return the slot state, or ``None`` while instrumentation is inert."""

    with _LOCK:
        _refresh_after_fork_locked()
        return None if _SLOT is None else _SLOT.state


def legacy_capture_active() -> bool:
    """Whether the occupied slot is the deprecated single-call adapter."""

    with _LOCK:
        _refresh_after_fork_locked()
        return _SLOT is not None and _SLOT.legacy


def slot_is_occupied() -> bool:
    with _LOCK:
        _refresh_after_fork_locked()
        return _SLOT is not None


def _matches(handle: VllmCaptureHandle, transaction: _Transaction | None) -> bool:
    return transaction is not None and handle._nonce is transaction.nonce and handle.key == transaction.key


def _retire_failure(transaction: _Transaction, reason: str) -> None:
    if transaction.legacy:
        return
    _RETIRED_TRANSACTION_IDS.append(transaction.key.transaction_id)
    _RETIRED_FAILURES.append((transaction.key, reason))


def _retired_failure(handle: object) -> str | None:
    if not isinstance(handle, VllmCaptureHandle):
        return None
    for key, reason in reversed(_RETIRED_FAILURES):
        if key == handle.key:
            return reason
    return None


def _report_failure(transaction: _Transaction) -> None:
    if transaction.failure_reported or transaction.terminal_failure is None:
        return
    transaction.failure_reported = True
    try:
        transaction.terminal_failure(transaction.failure_reason or "engine_capture_error")
    except Exception:
        logger.exception("vLLM full-distribution terminal-failure callback raised")


def _clear_evidence(transaction: _Transaction) -> None:
    transaction.calls.clear()
    transaction.requests.clear()
    transaction.seen_positions.clear()
    transaction.rows.clear()
    transaction.token_ids_stored = 0
    transaction.row_bytes = 0
    transaction.engine_manifest = None
    transaction.sealed_manifest = None
    transaction.exports.clear()
    transaction.acknowledgements.clear()


def _poison(transaction: _Transaction, reason: str) -> VllmCaptureError:
    if transaction.failure_reason is None:
        transaction.failure_reason = reason
    transaction.state = VllmCaptureState.POISONED
    _clear_evidence(transaction)
    _report_failure(transaction)
    return VllmCaptureError(f"vllm full-distribution transaction poisoned: {transaction.failure_reason}")


def poison_active(reason: str) -> None:
    """Latch a hot-path failure without raising through vLLM."""

    try:
        text = str(reason) if reason else "engine_capture_error"
    except Exception:
        text = "engine_capture_error"
    with _LOCK:
        _refresh_after_fork_locked()
        if _SLOT is not None and _SLOT.state not in (
            VllmCaptureState.POISONED,
            VllmCaptureState.ABORTED,
            VllmCaptureState.RELEASED,
        ):
            _poison(_SLOT, text)


def _array_value(values: object, index: int) -> object:
    return values[index]  # type: ignore[index]


def _runner_parallel_config(runner: object) -> object:
    direct = getattr(runner, "parallel_config", None)
    if direct is not None:
        return direct
    config = getattr(runner, "vllm_config", None)
    return None if config is None else getattr(config, "parallel_config", None)


def _validate_narrow_runtime(transaction: _Transaction, runner: object, grammar_output: object) -> None:
    if grammar_output is not None:
        raise VllmCaptureError("unsupported grammar output would mutate logits before capture")
    if bool(getattr(runner, "use_async_scheduling", False)):
        raise VllmCaptureError("unsupported asynchronous scheduling")
    if getattr(runner, "speculative_config", None) is not None:
        raise VllmCaptureError("unsupported speculative decoding")
    sampler = getattr(runner, "sampler", None)
    if getattr(sampler, "logprobs_mode", None) != "raw_logprobs":
        raise VllmCaptureError("sampler logprobs_mode must be raw_logprobs")
    if bool(getattr(runner, "num_prompt_logprobs", {})):
        raise VllmCaptureError("unsupported prompt-logprob traffic")

    parallel = _runner_parallel_config(runner)
    if parallel is None:
        raise VllmCaptureError("model runner has no resolved parallel_config")
    sizes = {
        "tensor_parallel_size": getattr(parallel, "tensor_parallel_size", None),
        "pipeline_parallel_size": getattr(parallel, "pipeline_parallel_size", None),
        "data_parallel_size": getattr(parallel, "data_parallel_size", None),
        "decode_context_parallel_size": getattr(parallel, "decode_context_parallel_size", None),
        # Not present in every pinned ParallelConfig spelling; absence means
        # the runtime has no separate prefill CP degree.
        "prefill_context_parallel_size": getattr(parallel, "prefill_context_parallel_size", 1),
    }
    bad = {name: value for name, value in sizes.items() if value != 1}
    if bad:
        raise VllmCaptureError(f"unsupported parallel sizes: {bad}")
    if bool(getattr(parallel, "enable_expert_parallel", False)) or bool(getattr(parallel, "enable_eplb", False)):
        raise VllmCaptureError("unsupported expert parallelism")
    if getattr(parallel, "world_size", 1) != 1:
        raise VllmCaptureError(f"unsupported worker world_size={getattr(parallel, 'world_size', None)!r}")

    if transaction.runner is None:
        transaction.runner = runner
    elif transaction.runner is not runner:
        raise VllmCaptureError("one transaction cannot span multiple model-runner instances")


def _stop_string_elided(request: object) -> bool:
    params = getattr(request, "sampling_params", None)
    if params is None:
        return False
    stop = getattr(params, "stop", None)
    return bool(stop) and not bool(getattr(params, "include_stop_str_in_output", False))


def _merge_history(
    transaction: _Transaction,
    request_id: str,
    request_object: object,
    history: tuple[int, ...],
) -> None:
    state = transaction.requests.get(request_id)
    if state is None:
        incoming = len(history)
        if incoming > transaction.expected_token_ids or incoming > transaction.max_token_ids:
            raise VllmCaptureError(
                f"token ids={incoming} exceed expected={transaction.expected_token_ids} "
                f"or max={transaction.max_token_ids}"
            )
        if transaction.retained_bytes + incoming * 4 > transaction.max_bytes:
            raise VllmCaptureError("token-ledger bytes exceed max_bytes")
        transaction.requests[request_id] = _RequestState(request_object, list(history))
        transaction.token_ids_stored += incoming
        return
    if state.request_object is not request_object:
        raise VllmCaptureError(f"request id {request_id!r} was reused in one transaction")
    if len(history) < len(state.token_ids) or tuple(state.token_ids) != history[: len(state.token_ids)]:
        raise VllmCaptureError(f"request {request_id!r} token history regressed or changed")
    incoming = len(history) - len(state.token_ids)
    if incoming:
        total = transaction.token_ids_stored + incoming
        if total > transaction.expected_token_ids or total > transaction.max_token_ids:
            raise VllmCaptureError(
                f"token ids={total} exceed expected={transaction.expected_token_ids} or max={transaction.max_token_ids}"
            )
        if transaction.retained_bytes + incoming * 4 > transaction.max_bytes:
            raise VllmCaptureError("token-ledger bytes exceed max_bytes")
        state.token_ids.extend(history[len(state.token_ids) :])
        transaction.token_ids_stored = total


def _derive_step_context(transaction: _Transaction, runner: object, grammar_output: object) -> _StepContext:
    _validate_narrow_runtime(transaction, runner, grammar_output)
    execute_state = getattr(runner, "execute_model_state", None)
    if execute_state is None:
        raise VllmCaptureError("active transaction reached sample_tokens without execute_model_state")
    state_spec = getattr(execute_state, "spec_decode_metadata", None)
    if state_spec is None and isinstance(execute_state, tuple) and len(execute_state) > 2:
        state_spec = execute_state[2]
    if state_spec is not None:
        raise VllmCaptureError("unsupported speculative decode metadata")
    logits = getattr(execute_state, "logits", None)
    if logits is None and isinstance(execute_state, tuple) and len(execute_state) > 1:
        logits = execute_state[1]
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise VllmCaptureError(f"model-runner logits shape={getattr(logits, 'shape', None)}; expected [N,V]")

    batch = getattr(runner, "input_batch", None)
    if batch is None:
        raise VllmCaptureError("model runner has no input_batch")
    num_reqs = getattr(batch, "num_reqs", None)
    if isinstance(num_reqs, bool) or not isinstance(num_reqs, int) or num_reqs <= 0:
        raise VllmCaptureError(f"input_batch.num_reqs={num_reqs!r}; expected a positive integer")
    req_ids = tuple(getattr(batch, "req_ids", ())[:num_reqs])
    if len(req_ids) != num_reqs or len(set(req_ids)) != num_reqs:
        raise VllmCaptureError("input_batch request ids are missing or duplicate")
    if logits.shape[0] != num_reqs:
        raise VllmCaptureError(f"model-runner logits rows={logits.shape[0]} request rows={num_reqs}")
    if logits.shape[1] != transaction.expected_vocab:
        raise VllmCaptureError(f"model-runner vocab={logits.shape[1]} expected_vocab={transaction.expected_vocab}")
    sampling_metadata = getattr(batch, "sampling_metadata", None)
    if sampling_metadata is None:
        raise VllmCaptureError("input_batch has no sampling_metadata")
    max_num_logprobs = getattr(sampling_metadata, "max_num_logprobs", None)
    specific_logprobs = getattr(sampling_metadata, "logprob_token_ids", None)
    if max_num_logprobs is None and not specific_logprobs:
        raise VllmCaptureError("sampling metadata does not request sampled logprobs")
    if max_num_logprobs == -1:
        raise VllmCaptureError(
            "full unsorted vLLM logprob output has no sampled-token column; request sampled logprobs"
        )

    positions = getattr(runner, "optimistic_seq_lens_cpu", None)
    discard_owner = getattr(runner, "discard_request_mask", None)
    discard = getattr(discard_owner, "np", discard_owner)
    known_lengths = getattr(batch, "num_tokens_no_spec", None)
    token_ids = getattr(batch, "token_ids_cpu", None)
    is_token_ids = getattr(batch, "is_token_ids", None)
    requests = getattr(runner, "requests", None)
    if any(value is None for value in (positions, discard, known_lengths, token_ids, requests)):
        raise VllmCaptureError("model runner is missing request/position/discard/token metadata")

    step_rows: list[_StepRow] = []
    for index, request_id in enumerate(req_ids):
        if not isinstance(request_id, str) or not request_id:
            raise VllmCaptureError("input_batch contains an invalid request id")
        request_object = requests.get(request_id)
        if request_object is None:
            raise VllmCaptureError(f"request {request_id!r} is absent from runner.requests")
        if bool(getattr(request_object, "mm_features", None)):
            raise VllmCaptureError(f"request {request_id!r} uses unsupported multimodal inputs")
        if getattr(request_object, "prompt_embeds", None) is not None:
            raise VllmCaptureError(f"request {request_id!r} uses unsupported prompt embeddings")
        if getattr(request_object, "lora_request", None) is not None:
            raise VllmCaptureError(f"request {request_id!r} uses unsupported LoRA")
        sampling_params = getattr(request_object, "sampling_params", None)
        if sampling_params is not None and getattr(sampling_params, "prompt_logprobs", None) is not None:
            raise VllmCaptureError(f"request {request_id!r} uses unsupported prompt logprobs")
        if _stop_string_elided(request_object):
            raise VllmCaptureError(f"request {request_id!r} uses unsupported stop-string elision")
        position = int(_array_value(positions, index))
        known = int(_array_value(known_lengths, index))
        discarded = bool(_array_value(discard, index))
        if position < 0 or position > known:
            raise VllmCaptureError(f"request {request_id!r} position={position} known_tokens={known}")
        if discarded != (position < known):
            raise VllmCaptureError(
                f"request {request_id!r} discard={discarded} disagrees with position={position} known_tokens={known}"
            )
        if not discarded and position != known:
            raise VllmCaptureError(f"kept request {request_id!r} position={position} != num_tokens_no_spec={known}")
        if is_token_ids is not None:
            flags = _array_value(is_token_ids, index)[:position]
            if not bool(flags.all()):
                raise VllmCaptureError(f"request {request_id!r} history contains prompt embeddings")
        history_values = _array_value(token_ids, index)[:position]
        history = tuple(int(token) for token in history_values)
        if len(history) != position or any(token < 0 or token > _U32_MASK for token in history):
            raise VllmCaptureError(f"request {request_id!r} has an invalid exact token history")
        occurrence = RowOccurrence(request_id, position)
        if occurrence in transaction.seen_positions:
            raise VllmCaptureError(f"duplicate or discarded-then-emitted occurrence {occurrence!r}")
        _merge_history(transaction, request_id, request_object, history)
        transaction.seen_positions.add(occurrence)
        step_rows.append(_StepRow(occurrence, discarded))

    kept = sum(not row.discarded for row in step_rows)
    if len(transaction.rows) + kept > transaction.expected_rows:
        raise VllmCaptureError(
            f"engine rows={len(transaction.rows) + kept} exceed expected_rows={transaction.expected_rows}"
        )
    if len(transaction.rows) + kept > transaction.max_rows:
        raise VllmCaptureError(f"engine rows={len(transaction.rows) + kept} exceed max_rows={transaction.max_rows}")
    if len(transaction.seen_positions) > transaction.max_rows:
        raise VllmCaptureError(
            f"model-runner observed rows={len(transaction.seen_positions)} exceed max_rows={transaction.max_rows}"
        )
    return _StepContext(transaction.nonce, len(transaction.calls), req_ids, tuple(step_rows))


def enter_sample_tokens(runner: object, grammar_output: object) -> _SampleLease | None:
    """Open one engine-derived context; poison rather than raise on failure."""

    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        if transaction is None or transaction.legacy:
            return None
        # vLLM also invokes sample_tokens for transport-only steps whose model
        # runner has no execute state. They execute no sampler and own no row.
        if getattr(runner, "execute_model_state", None) is None:
            return None
        if transaction.state is not VllmCaptureState.CAPTURING:
            if transaction.state not in (
                VllmCaptureState.POISONED,
                VllmCaptureState.ABORTED,
                VllmCaptureState.RELEASED,
            ):
                _poison(transaction, f"late sample_tokens call in state={transaction.state.value}")
            return None
        if transaction.open_contexts or _SAMPLE_CONTEXT.get() is not None:
            _poison(transaction, "concurrent, nested, or stale sample_tokens context")
            return None
        try:
            context = _derive_step_context(transaction, runner, grammar_output)
            token = _SAMPLE_CONTEXT.set(context)
        except Exception as exc:
            _poison(transaction, f"model_runner_context={type(exc).__name__}: {exc}")
            return None
        transaction.calls.append(context)
        transaction.open_contexts = 1
        return _SampleLease(transaction.nonce, context, token)


def _capture_legacy(transaction: _Transaction, rows: torch.Tensor, temperature: torch.Tensor | None) -> bool:
    contexts = transaction.legacy_contexts
    if contexts is None:
        raise _poison(transaction, "legacy sampler call has no row contexts")
    transaction.legacy_contexts = None
    if not isinstance(rows, torch.Tensor) or rows.ndim != 2 or rows.shape[0] != len(contexts):
        row_count = rows.shape[0] if isinstance(rows, torch.Tensor) and rows.ndim else None
        raise _poison(
            transaction,
            f"row-context count mismatch: contexts={len(contexts)} rows={row_count}",
        )
    try:
        assert transaction.observer is not None
        transaction.observer(rows, temperature, contexts)
    except Exception as exc:
        _poison(transaction, f"observer failed: {type(exc).__name__}: {exc}")
        raise
    transaction.state = VllmCaptureState.FROZEN
    return True


def capture_sampler_output(rows: torch.Tensor, temperature: torch.Tensor | None) -> bool:
    """Copy actual kept fp32 rows; transaction instrumentation failures never escape."""

    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        if transaction is None:
            return False
        if transaction.legacy:
            return _capture_legacy(transaction, rows, temperature)
        if transaction.state is not VllmCaptureState.CAPTURING:
            if transaction.state not in (
                VllmCaptureState.POISONED,
                VllmCaptureState.ABORTED,
                VllmCaptureState.RELEASED,
            ):
                _poison(transaction, f"late sampler call in state={transaction.state.value}")
            return False
        context = _SAMPLE_CONTEXT.get()
        if context is None or context.transaction_nonce is not transaction.nonce:
            _poison(transaction, "sampler call occurred outside its sample_tokens context")
            return False
        if context.consumed:
            _poison(transaction, "one sample_tokens context reached compute_logprobs more than once")
            return False
        context.consumed = True
        try:
            if not isinstance(rows, torch.Tensor) or rows.ndim != 2 or rows.numel() == 0:
                raise VllmCaptureError(f"sampler output shape={getattr(rows, 'shape', None)}; expected non-empty [N,V]")
            if rows.shape[0] != len(context.rows):
                raise VllmCaptureError(f"sampler rows={rows.shape[0]} contexts={len(context.rows)}")
            if rows.shape[1] != transaction.expected_vocab or rows.shape[1] > transaction.max_vocab:
                raise VllmCaptureError(
                    f"sampler vocab={rows.shape[1]} expected={transaction.expected_vocab} max={transaction.max_vocab}"
                )
            if rows.dtype is not torch.float32:
                raise VllmCaptureError(f"sampler output dtype={rows.dtype}; expected torch.float32")
            if not rows.is_contiguous():
                raise VllmCaptureError("sampler output must be contiguous")
            if rows.device.type not in ("cpu", "cuda"):
                raise VllmCaptureError(f"sampler output device={rows.device}; expected CPU or CUDA")
            if not bool(torch.isfinite(rows).all().item()):
                raise VllmCaptureError("sampler output contains NaN or infinity")
            bits = temperature_fp32_bits(temperature)
            if bits != transaction.temperature_fp32_bits:
                raise VllmCaptureError(
                    "score-temperature mismatch: "
                    f"expected=0x{transaction.temperature_fp32_bits:08x} actual=0x{bits:08x}"
                )
            kept_indices = [index for index, item in enumerate(context.rows) if not item.discarded]
            incoming_bytes = len(kept_indices) * rows.shape[1] * rows.element_size()
            if transaction.retained_bytes + incoming_bytes > transaction.max_bytes:
                raise VllmCaptureError(
                    f"retained bytes={transaction.retained_bytes + incoming_bytes} "
                    f"exceed max_bytes={transaction.max_bytes}"
                )
            if kept_indices:
                for index in kept_indices:
                    metadata = context.rows[index]
                    if metadata.occurrence in transaction.rows:
                        raise VllmCaptureError(f"duplicate engine row {metadata.occurrence!r}")
                    # One backing allocation per occurrence is intentional:
                    # acknowledging one exported row must actually release that
                    # row instead of retaining an entire sampler batch through a view.
                    owned = rows[index : index + 1].detach().to(device="cpu", copy=True).contiguous()
                    row = owned[0]
                    transaction.rows[metadata.occurrence] = _StoredRow(metadata.occurrence, row)
                transaction.row_bytes += incoming_bytes
            return True
        except Exception as exc:
            _poison(transaction, f"sampler_capture={type(exc).__name__}: {exc}")
            return False


def _output_arrays(result: object, expected_rows: int) -> tuple[object, object]:
    logprobs = getattr(result, "logprobs", None)
    if logprobs is None:
        raise VllmCaptureError("ModelRunnerOutput has no sampled logprobs")
    token_ids = getattr(logprobs, "logprob_token_ids", None)
    values = getattr(logprobs, "logprobs", None)
    if token_ids is None or values is None:
        raise VllmCaptureError("ModelRunnerOutput logprobs are missing token/value arrays")
    if isinstance(token_ids, torch.Tensor):
        token_shape = tuple(token_ids.shape)
        token_dtype_ok = token_ids.dtype in (torch.int32, torch.int64)
    else:
        import numpy as np

        token_shape = tuple(token_ids.shape) if isinstance(token_ids, np.ndarray) else ()
        token_dtype_ok = isinstance(token_ids, np.ndarray) and np.issubdtype(token_ids.dtype, np.integer)
    if len(token_shape) != 2 or token_shape[0] != expected_rows or not token_dtype_ok:
        raise VllmCaptureError("ModelRunnerOutput sampled token ids must be a rank-2 integer tensor or ndarray")
    if isinstance(values, torch.Tensor):
        value_shape = tuple(values.shape)
        value_dtype_ok = values.dtype is torch.float32
    else:
        import numpy as np

        value_shape = tuple(values.shape) if isinstance(values, np.ndarray) else ()
        value_dtype_ok = isinstance(values, np.ndarray) and values.dtype == np.float32
    if len(value_shape) != 2 or value_shape[0] != expected_rows or not value_dtype_ok:
        raise VllmCaptureError("ModelRunnerOutput sampled logprobs must be a rank-2 fp32 tensor or ndarray")
    if token_shape != value_shape:
        raise VllmCaptureError("ModelRunnerOutput sampled token/value shapes differ")
    if len(token_ids) != expected_rows or len(values) != expected_rows:
        raise VllmCaptureError("ModelRunnerOutput logprob row count differs from request count")
    return token_ids, values


def _append_action(transaction: _Transaction, occurrence: RowOccurrence, token_id: int) -> None:
    request = transaction.requests[occurrence.request_id]
    position = occurrence.absolute_position
    if len(request.token_ids) != position:
        raise VllmCaptureError(f"request ledger length={len(request.token_ids)} before action position={position}")
    total = transaction.token_ids_stored + 1
    if total > transaction.expected_token_ids or total > transaction.max_token_ids:
        raise VllmCaptureError(
            f"token ids={total} exceed expected={transaction.expected_token_ids} or max={transaction.max_token_ids}"
        )
    if transaction.retained_bytes + 4 > transaction.max_bytes:
        raise VllmCaptureError("sampled action makes token-ledger bytes exceed max_bytes")
    request.token_ids.append(token_id)
    transaction.token_ids_stored = total


def _bind_final_output(transaction: _Transaction, context: _StepContext, result: object) -> None:
    if not context.consumed:
        raise VllmCaptureError("sample_tokens returned without one compute_logprobs consumption")
    req_ids = tuple(getattr(result, "req_ids", ()))
    if req_ids != context.req_ids:
        raise VllmCaptureError(f"ModelRunnerOutput request order={req_ids!r} captured={context.req_ids!r}")
    expected_mapping = {request_id: index for index, request_id in enumerate(context.req_ids)}
    if getattr(result, "req_id_to_index", None) != expected_mapping:
        raise VllmCaptureError("ModelRunnerOutput req_id_to_index disagrees with captured order")
    sampled = getattr(result, "sampled_token_ids", None)
    if not isinstance(sampled, list) or len(sampled) != len(context.rows):
        raise VllmCaptureError("ModelRunnerOutput sampled_token_ids has the wrong request count")
    if bool(getattr(result, "prompt_logprobs_dict", {})):
        raise VllmCaptureError("unsupported prompt-logprob output")
    logprob_token_ids, logprob_values = _output_arrays(result, len(context.rows))

    for index, metadata in enumerate(context.rows):
        emitted = sampled[index]
        if metadata.discarded:
            if emitted:
                raise VllmCaptureError(f"discarded row later appeared as emitted occurrence {metadata.occurrence!r}")
            continue
        if not isinstance(emitted, list) or len(emitted) != 1:
            raise VllmCaptureError(f"kept occurrence {metadata.occurrence!r} emitted {emitted!r}; expected one token")
        action = emitted[0]
        if isinstance(action, bool) or not isinstance(action, int):
            raise VllmCaptureError(f"emitted action for {metadata.occurrence!r} is not an integer")
        record = transaction.rows.get(metadata.occurrence)
        if record is None:
            raise VllmCaptureError(f"kept occurrence {metadata.occurrence!r} has no captured row")
        if action < 0 or action >= record.row.shape[0]:
            raise VllmCaptureError(
                f"action={action} is outside vocab={record.row.shape[0]} for {metadata.occurrence!r}"
            )
        reported_tokens = _array_value(logprob_token_ids, index)
        reported_values = _array_value(logprob_values, index)
        if len(reported_tokens) < 1 or len(reported_values) < 1:
            raise VllmCaptureError("sampled-logprob arrays have no sampled-token column")
        reported_token = int(_array_value(reported_tokens, 0))
        if reported_token != action:
            raise VllmCaptureError(f"reported sampled token={reported_token} emitted action={action}")
        reported_bits = _matrix_fp32_bits(logprob_values, index, 0)
        row_bits = _row_fp32_bits(record.row, action)
        if reported_bits != row_bits:
            raise VllmCaptureError(
                f"sampled logprob mismatch for {metadata.occurrence!r}: "
                f"row=0x{row_bits:08x} reported=0x{reported_bits:08x}"
            )
        _append_action(transaction, metadata.occurrence, action)
        record.sampled_token_id = action
        record.sampled_logprob_bits = reported_bits
    context.output_bound = True


def _close_lease(lease: _SampleLease) -> None:
    try:
        _SAMPLE_CONTEXT.reset(lease.token)
    except Exception:
        _SAMPLE_CONTEXT.set(None)


def finish_sample_tokens(lease: _SampleLease | None, result: object) -> None:
    """Bind final output and close the context without changing or raising it."""

    if lease is None:
        return
    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        try:
            if transaction is None or transaction.nonce is not lease.transaction_nonce:
                return
            if transaction.state is VllmCaptureState.CAPTURING:
                try:
                    _bind_final_output(transaction, lease.context, result)
                except Exception as exc:
                    _poison(transaction, f"model_runner_output={type(exc).__name__}: {exc}")
        finally:
            if transaction is not None and transaction.nonce is lease.transaction_nonce:
                transaction.open_contexts = 0
            _close_lease(lease)


def fail_sample_tokens(lease: _SampleLease | None, exc: BaseException) -> None:
    """Poison after a producer exception; the wrapper re-raises the same exception."""

    if lease is None:
        return
    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        try:
            if transaction is not None and transaction.nonce is lease.transaction_nonce:
                _poison(transaction, f"sample_tokens_producer={type(exc).__name__}: {exc}")
                transaction.open_contexts = 0
        finally:
            _close_lease(lease)


def _require_handle(handle: VllmCaptureHandle) -> _Transaction:
    _refresh_after_fork_locked()
    transaction = _SLOT
    if not isinstance(handle, VllmCaptureHandle) or not _matches(handle, transaction):
        raise VllmCaptureError("stale vLLM capture handle")
    assert transaction is not None
    return transaction


def _raise_if_poisoned(transaction: _Transaction) -> None:
    if transaction.state is VllmCaptureState.POISONED:
        raise VllmCaptureError(transaction.failure_reason or "vLLM capture transaction is poisoned")


def freeze_capture(handle: VllmCaptureHandle) -> EngineManifest:
    """Disarm capture after every sampler call has a validated final output."""

    with _LOCK:
        transaction = _require_handle(handle)
        _raise_if_poisoned(transaction)
        if transaction.legacy:
            raise VllmCaptureError("legacy one-shot captures do not produce an EngineManifest")
        if transaction.state is not VllmCaptureState.CAPTURING:
            raise VllmCaptureError(f"cannot freeze in state={transaction.state.value}")
        if transaction.open_contexts:
            raise _poison(transaction, "cannot freeze with an open sample_tokens context")
        if not transaction.calls or any(not call.consumed or not call.output_bound for call in transaction.calls):
            raise _poison(transaction, "not every sample_tokens call was consumed and output-bound")
        if not transaction.rows:
            raise _poison(transaction, "cannot freeze an empty kept-row capture")
        for record in transaction.rows.values():
            if record.sampled_token_id is None or record.sampled_logprob_bits is None:
                raise _poison(transaction, f"unbound sampled action for {record.occurrence!r}")
        try:
            request_ids = {occurrence.request_id for occurrence in transaction.rows}
            ledgers = tuple(
                RequestLedger(request_id, tuple(state.token_ids))
                for request_id, state in transaction.requests.items()
                if request_id in request_ids
            )
            occurrences = tuple(
                EngineOccurrence(
                    record.occurrence,
                    record.sampled_token_id,
                    record.sampled_logprob_bits,
                )
                for record in transaction.rows.values()
            )
            assert transaction.weight is not None
            assert transaction.temperature_fp32_bits is not None
            manifest = EngineManifest(
                transaction.key,
                transaction.weight,
                ledgers,
                occurrences,
                transaction.temperature_fp32_bits,
                transaction.expected_vocab,
            )
        except Exception as exc:
            raise _poison(
                transaction,
                f"engine_manifest={type(exc).__name__}: {exc}",
            ) from exc
        transaction.engine_manifest = manifest
        # The immutable manifest now owns the single ledger copy. Capture-only
        # mutable lists and runner/request references are no longer needed.
        transaction.calls.clear()
        transaction.requests.clear()
        transaction.seen_positions.clear()
        transaction.runner = None
        transaction.state = VllmCaptureState.FROZEN
        return manifest


def seal_capture(
    handle: VllmCaptureHandle,
    dispositions: Sequence[RowDisposition],
) -> SealedManifest:
    """Join caller dispositions and discard every non-TRAIN raw row."""

    with _LOCK:
        transaction = _require_handle(handle)
        _raise_if_poisoned(transaction)
        if transaction.state is not VllmCaptureState.FROZEN or transaction.engine_manifest is None:
            raise VllmCaptureError(f"cannot seal in state={transaction.state.value}")
        try:
            submitted = tuple(dispositions)
        except Exception as exc:
            raise _poison(
                transaction,
                f"caller_dispositions={type(exc).__name__}: {exc}",
            ) from exc
        if not submitted or any(not isinstance(item, RowDisposition) for item in submitted):
            raise _poison(transaction, "seal requires RowDisposition values")
        if len({item.occurrence for item in submitted}) != len(submitted):
            raise _poison(transaction, "duplicate caller disposition occurrence")
        by_occurrence = {item.occurrence: item for item in submitted}
        engine_keys = set(transaction.rows)
        for occurrence in engine_keys:
            disposition = by_occurrence.get(occurrence)
            if disposition is None or disposition.kind is Disposition.SYNTHETIC:
                raise _poison(transaction, f"engine occurrence lacks a valid disposition: {occurrence!r}")
        for disposition in submitted:
            if disposition.occurrence not in engine_keys and disposition.kind is not Disposition.SYNTHETIC:
                raise _poison(
                    transaction,
                    f"non-synthetic disposition lacks an engine occurrence: {disposition.occurrence!r}",
                )
        train = [item for item in submitted if item.kind is Disposition.TRAIN]
        if not train:
            raise _poison(transaction, "sealed transaction has no TRAIN occurrence")
        for disposition in train:
            record = transaction.rows[disposition.occurrence]
            if disposition.rollout_logprob_bits != record.sampled_logprob_bits:
                raise _poison(transaction, f"rollout sampled link differs for {disposition.occurrence!r}")
        try:
            sealed = SealedManifest(transaction.engine_manifest, submitted)
        except Exception as exc:
            raise _poison(
                transaction,
                f"sealed_manifest={type(exc).__name__}: {exc}",
            ) from exc
        for occurrence in tuple(transaction.rows):
            if by_occurrence[occurrence].kind is not Disposition.TRAIN:
                record = transaction.rows.pop(occurrence)
                transaction.row_bytes -= record.row.numel() * record.row.element_size()
        transaction.sealed_manifest = sealed
        transaction.state = VllmCaptureState.SEALED
        return sealed


def export_chunk(
    handle: VllmCaptureHandle,
    *,
    max_rows: int,
) -> EngineRowChunk | None:
    """Export an independent lossless TRAIN-row chunk without releasing it."""

    limit = _positive_int("export max_rows", max_rows)
    with _LOCK:
        transaction = _require_handle(handle)
        _raise_if_poisoned(transaction)
        if transaction.state is not VllmCaptureState.SEALED:
            raise VllmCaptureError(f"cannot export in state={transaction.state.value}")
        available = [record for record in transaction.rows.values() if record.exported_chunk_index is None]
        if not available:
            return None
        requested = min(limit, len(available))
        row_bytes_per = transaction.expected_vocab * 4
        copy_capacity = (transaction.max_bytes - transaction.retained_bytes) // row_bytes_per
        # A one-row chunk is a zero-copy view of that row's private [1,V]
        # backing allocation. Larger chunks require one temporary stack output;
        # admit only as many rows as fit under the same hard byte cap.
        selected_count = min(requested, copy_capacity) if copy_capacity >= 2 else 1
        selected = available[:selected_count]
        chunk_index = transaction.next_chunk_index
        transaction.next_chunk_index += 1
        occurrences = tuple(record.occurrence for record in selected)
        if selected_count == 1:
            rows = selected[0].row.unsqueeze(0)
        else:
            rows = torch.stack([record.row for record in selected], dim=0).contiguous()
        assert transaction.weight is not None
        assert transaction.temperature_fp32_bits is not None
        try:
            chunk = EngineRowChunk(
                transaction.key,
                chunk_index,
                transaction.weight,
                transaction.temperature_fp32_bits,
                occurrences,
                rows,
            )
        except Exception as exc:
            raise _poison(
                transaction,
                f"engine_chunk={type(exc).__name__}: {exc}",
            ) from exc
        # The exported tensor becomes the worker's backing allocation too.
        # This drops the independent captured-row allocations instead of
        # retaining a second unaccounted copy until acknowledgement. All views
        # share one chunk, and acknowledgement always releases the whole chunk.
        for row_index, record in enumerate(selected):
            record.row = rows[row_index]
            record.exported_chunk_index = chunk_index
        row_bytes = rows.numel() * rows.element_size()
        transaction.exports[chunk_index] = _Export(chunk, row_bytes)
        return chunk


def acknowledge_chunk(
    handle: VllmCaptureHandle,
    receipt: ChunkReceipt,
) -> ReleaseAcknowledgement:
    """Release one exported chunk after the destination owns its exact copy."""

    with _LOCK:
        transaction = _require_handle(handle)
        _raise_if_poisoned(transaction)
        if transaction.state is not VllmCaptureState.SEALED:
            raise VllmCaptureError(f"cannot acknowledge in state={transaction.state.value}")
        if not isinstance(receipt, ChunkReceipt):
            raise _poison(transaction, "release receipt has the wrong type")
        exported = transaction.exports.get(receipt.chunk_index)
        if receipt.key != transaction.key or exported is None:
            raise _poison(transaction, "stale generation or unknown chunk receipt")
        expected = exported.chunk
        if receipt.occurrences != expected.occurrences or receipt.row_bytes != exported.row_bytes:
            raise _poison(transaction, "chunk receipt does not exactly match the exported rows")
        try:
            acknowledgement = ReleaseAcknowledgement.from_receipt(receipt)
        except Exception as exc:
            raise _poison(
                transaction,
                f"release_acknowledgement={type(exc).__name__}: {exc}",
            ) from exc
        for occurrence in expected.occurrences:
            record = transaction.rows.pop(occurrence, None)
            if record is None:
                raise _poison(transaction, f"receipt attempted to release missing row {occurrence!r}")
            transaction.row_bytes -= record.row.numel() * record.row.element_size()
        del transaction.exports[receipt.chunk_index]
        transaction.acknowledgements.append(acknowledgement)
        return acknowledgement


def abort_capture(handle: VllmCaptureHandle, reason: str = "capture aborted") -> None:
    """Abort a healthy transaction; an existing POISONED state stays sticky."""

    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        if not _matches(handle, transaction):
            return
        assert transaction is not None
        if transaction.state in (VllmCaptureState.POISONED, VllmCaptureState.RELEASED):
            return
        transaction.failure_reason = transaction.failure_reason or str(reason)
        transaction.state = VllmCaptureState.ABORTED
        _clear_evidence(transaction)
        _report_failure(transaction)


def release_capture(handle: VllmCaptureHandle) -> VllmCaptureResult | None:
    """Vacate the slot; success requires seal and acknowledgements for all rows."""

    with _LOCK:
        global _LAST_SUCCESS, _SLOT
        _refresh_after_fork_locked()
        transaction = _SLOT
        if not _matches(handle, transaction):
            if reason := _retired_failure(handle):
                raise VllmCaptureError(reason)
            if isinstance(handle, VllmCaptureHandle) and _LAST_SUCCESS is not None:
                if _LAST_SUCCESS.key == handle.key:
                    return _LAST_SUCCESS
            raise VllmCaptureError("stale or unknown vLLM capture handle")
        assert transaction is not None
        if transaction.open_contexts:
            _poison(transaction, "cannot release with an open sample_tokens context")
        if transaction.state is VllmCaptureState.POISONED:
            reason = transaction.failure_reason or "vLLM capture transaction is poisoned"
            _clear_evidence(transaction)
            transaction.state = VllmCaptureState.RELEASED
            _retire_failure(transaction, reason)
            _SAMPLE_CONTEXT.set(None)
            _SLOT = None
            raise VllmCaptureError(reason)
        if transaction.state is VllmCaptureState.ABORTED:
            reason = transaction.failure_reason or "vLLM capture transaction was aborted"
            transaction.state = VllmCaptureState.RELEASED
            _retire_failure(transaction, reason)
            _SAMPLE_CONTEXT.set(None)
            _SLOT = None
            raise VllmCaptureError(reason)
        if transaction.legacy:
            if transaction.state is not VllmCaptureState.FROZEN:
                _poison(transaction, "legacy capture released before sampler consumption")
                reason = transaction.failure_reason or "legacy capture incomplete"
                transaction.state = VllmCaptureState.RELEASED
                _SAMPLE_CONTEXT.set(None)
                _SLOT = None
                raise VllmCaptureError(reason)
            transaction.state = VllmCaptureState.RELEASED
            _SAMPLE_CONTEXT.set(None)
            _SLOT = None
            return None
        if transaction.state is not VllmCaptureState.SEALED:
            _poison(transaction, f"release requires a sealed transaction, got {transaction.state.value}")
        elif transaction.rows or transaction.exports:
            _poison(transaction, "release has outstanding rows or missing chunk acknowledgement")
        if transaction.state is VllmCaptureState.POISONED:
            reason = transaction.failure_reason or "vLLM capture transaction is poisoned"
            transaction.state = VllmCaptureState.RELEASED
            _retire_failure(transaction, reason)
            _SAMPLE_CONTEXT.set(None)
            _SLOT = None
            raise VllmCaptureError(reason)
        assert transaction.engine_manifest is not None
        assert transaction.sealed_manifest is not None
        proof = WorkerReleaseProof(
            transaction.key,
            transaction.sealed_manifest,
            tuple(transaction.acknowledgements),
        )
        result = VllmCaptureResult(proof)
        _clear_evidence(transaction)
        transaction.state = VllmCaptureState.RELEASED
        _RETIRED_TRANSACTION_IDS.append(transaction.key.transaction_id)
        _LAST_SUCCESS = result
        _SAMPLE_CONTEXT.set(None)
        _SLOT = None
        return result


def release_legacy_capture(handle: VllmCaptureHandle) -> None:
    """Idempotently clean the compatibility one-shot transaction."""

    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        if not _matches(handle, transaction):
            return
        assert transaction is not None
        if transaction.state is VllmCaptureState.CAPTURING:
            abort_capture(handle, "legacy capture released before sampler consumption")
        try:
            release_capture(handle)
        except VllmCaptureError:
            pass


def settle_legacy_capture() -> None:
    """Auto-release the deprecated one-shot bridge after its sampler call."""

    with _LOCK:
        _refresh_after_fork_locked()
        transaction = _SLOT
        if transaction is None or not transaction.legacy:
            return
        handle = VllmCaptureHandle(transaction.key, transaction.nonce)
        if transaction.state is VllmCaptureState.CAPTURING:
            abort_capture(handle, "legacy sampler call completed without capture")
        try:
            release_capture(handle)
        except VllmCaptureError:
            pass


def _reset_for_tests() -> None:
    global _GENERATION, _LAST_SUCCESS, _PROCESS_INCARNATION, _PROCESS_PID, _SLOT
    with _LOCK:
        _SLOT = None
        _GENERATION = 0
        _PROCESS_PID = _PID_PROVIDER()
        _PROCESS_INCARNATION = f"{_PROCESS_PID}:{uuid.uuid4().hex}"
        _LAST_SUCCESS = None
        _RETIRED_TRANSACTION_IDS.clear()
        _RETIRED_FAILURES.clear()
        _SAMPLE_CONTEXT.set(None)


__all__ = [
    "MODEL_RUNNER_HOOK_MARKER",
    "SAMPLER_HOOK_MARKER",
    "VllmCaptureError",
    "VllmCaptureHandle",
    "VllmCaptureResult",
    "VllmCaptureState",
    "abort_capture",
    "acknowledge_chunk",
    "active_transaction_id",
    "begin_capture",
    "capture_mode",
    "capture_sampler_output",
    "enter_sample_tokens",
    "export_chunk",
    "fail_sample_tokens",
    "finish_sample_tokens",
    "freeze_capture",
    "legacy_capture_active",
    "poison_active",
    "release_capture",
    "release_legacy_capture",
    "seal_capture",
    "settle_legacy_capture",
    "slot_is_occupied",
    "temperature_fp32_bits",
]
