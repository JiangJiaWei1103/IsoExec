"""Exact full-distribution evidence and a harness-scoped pre-training gate.

This module owns the CPU artifact used by the Phase-1 C+D validation harness:

* D is an exact comparison of every raw-logprob ``float32`` bit in every expected
  ``[V]`` row.  ``int32`` is a same-storage *view* of those bits, not a numeric
  conversion.
* C is :func:`verify_then_train`: it can invoke a complete training callback only
  after a populated session has verified every expected row.  The callback contract
  is gradient-enabled forward, backward, and optimizer update in that order; the
  generic gate can check callability but cannot inspect the callback's implementation.

The session is bounded, single-use, and fail-closed.  Captures keep an owned CPU copy,
but also remember the producer storage address long enough to reject a trainer/engine
false pass caused by wiring both sides to the same allocation.  Address reuse can
therefore cause a spurious refusal; that is preferable to a false pass.  The class is
not thread-safe.
"""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Self

import torch

from . import Refusal

Side = Literal["trainer", "engine"]
WeightIdentityKind = Literal["source_sha256", "applied_sha256", "harness"]

_SIDES: tuple[Side, Side] = ("trainer", "engine")
_WEIGHT_IDENTITY_KINDS = frozenset(("source_sha256", "applied_sha256", "harness"))
_U32_MASK = (1 << 32) - 1
_U32_SIGN = 1 << 31


class FullDistributionRefusal(Refusal):
    """The full-distribution evidence is incomplete, invalid, or divergent."""


@dataclass(frozen=True)
class WeightIdentity:
    """Which exact weight snapshot produced a row.

    ``harness`` is explicitly caller-asserted.  The two SHA kinds remain distinct even
    when their values happen to contain the same text.
    """

    kind: WeightIdentityKind
    value: str

    def __post_init__(self) -> None:
        if self.kind not in _WEIGHT_IDENTITY_KINDS:
            raise ValueError(
                f"full_distribution.identity.weight.kind={self.kind!r}; "
                f"expected one of {sorted(_WEIGHT_IDENTITY_KINDS)}"
            )
        if not isinstance(self.value, str) or not self.value:
            raise ValueError("full_distribution.identity.weight.value must be a non-empty string")
        if self.kind != "harness" and (
            len(self.value) != 64 or any(character not in "0123456789abcdef" for character in self.value)
        ):
            raise ValueError(f"full_distribution.identity.weight.value must be a lowercase 64-hex {self.kind} digest")


@dataclass(frozen=True)
class RowContext:
    """Caller-owned facts available before a producer materializes its row.

    Temperature and vocabulary width are deliberately absent: capture derives them
    from the producer output instead of trusting predicted metadata.
    """

    weight: WeightIdentity
    history: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.weight, WeightIdentity):
            raise TypeError("full_distribution.identity.weight must be a WeightIdentity")
        if not isinstance(self.history, tuple) or any(
            isinstance(token, bool) or not isinstance(token, int) for token in self.history
        ):
            raise TypeError("full_distribution.identity.history must be an exact tuple of integer token ids")
        if any(token < 0 for token in self.history):
            raise ValueError("full_distribution.identity.history token ids must be non-negative")


@dataclass(frozen=True)
class RowIdentity:
    """Semantic identity of one next-token full-vocabulary raw-logprob row."""

    weight: WeightIdentity
    history: tuple[int, ...]
    temperature_fp32_bits: int
    vocab_size: int

    def __post_init__(self) -> None:
        RowContext(self.weight, self.history)
        if (
            isinstance(self.temperature_fp32_bits, bool)
            or not isinstance(self.temperature_fp32_bits, int)
            or not 0 <= self.temperature_fp32_bits <= _U32_MASK
        ):
            raise ValueError("full_distribution.identity.temperature_fp32_bits must be an unsigned 32-bit integer")
        temperature = struct.unpack("!f", struct.pack("!I", self.temperature_fp32_bits))[0]
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(
                "full_distribution.identity.temperature_fp32_bits must encode a finite positive fp32 divisor"
            )
        if isinstance(self.vocab_size, bool) or not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
            raise ValueError("full_distribution.identity.vocab_size must be a positive integer")


@dataclass(frozen=True)
class FullDistributionMismatch:
    """Diagnostic for one unequal row; equality itself is decided only by bit views."""

    first_token: int
    trainer_value: float
    engine_value: float
    trainer_u32: int
    engine_u32: int
    mismatch_count: int
    diagnostic_ulp_distance: int


class FullDistributionState(str, Enum):
    """Observable states of one single-use evidence transaction."""

    EMPTY = "empty"
    CAPTURING = "capturing"
    COMPLETE = "complete"
    COMPARING = "comparing"
    VERIFIED = "verified"
    FAILED = "failed"
    RELEASED = "released"


def fp32_scalar_bits(value: torch.Tensor) -> int:
    """Return a producer scalar's raw fp32 bits without converting its dtype.

    Runtime producers use this on the exact temperature buffer element that divided
    their logits.  Reading a CUDA scalar synchronizes that producer stream; the first
    draft exercises only the CPU path.
    """

    if not isinstance(value, torch.Tensor):
        raise TypeError("full_distribution.temperature must be a torch.Tensor")
    if value.dtype is not torch.float32:
        raise FullDistributionRefusal(
            f"full_distribution.temperature.dtype={value.dtype}; expected torch.float32 before reading bits"
        )
    if value.numel() != 1:
        raise FullDistributionRefusal(
            f"full_distribution.temperature.shape={tuple(value.shape)}; expected exactly one fp32 divisor"
        )
    bits = int(value.detach().reshape(1).view(torch.int32)[0].item()) & _U32_MASK
    temperature = struct.unpack("!f", struct.pack("!I", bits))[0]
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise FullDistributionRefusal(
            f"full_distribution.temperature.bits=0x{bits:08x}; expected a finite positive fp32 divisor"
        )
    return bits


def _validate_row(row: torch.Tensor, *, field: str, require_cpu: bool) -> None:
    if not isinstance(row, torch.Tensor):
        raise FullDistributionRefusal(f"{field}.type={type(row).__name__}; expected torch.Tensor")
    if row.dtype is not torch.float32:
        raise FullDistributionRefusal(f"{field}.dtype={row.dtype}; expected torch.float32 with no conversion")
    if row.ndim != 1 or row.numel() == 0:
        raise FullDistributionRefusal(f"{field}.shape={tuple(row.shape)}; expected a non-empty [V] row")
    if not row.is_contiguous():
        raise FullDistributionRefusal(f"{field}.contiguous=False; the producer must supply a contiguous [V] row")
    if row.device.type not in ("cpu", "cuda"):
        raise FullDistributionRefusal(f"{field}.device={row.device}; expected CPU or CUDA")
    if require_cpu and row.device.type != "cpu":
        raise FullDistributionRefusal(f"{field}.device={row.device}; owned comparison artifacts must be on CPU")
    if not bool(torch.isfinite(row).all().item()):
        raise FullDistributionRefusal(f"{field}.finite=False; Phase-1 refuses NaN and infinity")


def _u32(value: torch.Tensor) -> int:
    return int(value.item()) & _U32_MASK


def _ordered_u32(bits: int) -> int:
    """Map IEEE-754 bits to an integer order used only for ULP diagnostics."""

    return (~bits & _U32_MASK) if bits & _U32_SIGN else bits | _U32_SIGN


def compare_full_distribution(
    trainer: torch.Tensor,
    engine: torch.Tensor,
) -> FullDistributionMismatch | None:
    """Compare two owned ``[V]`` fp32 rows by every raw bit.

    ``None`` is the exact-match result.  A non-``None`` record is diagnostic evidence
    for the mismatch; no tolerance, value comparison, hash, or ULP threshold can turn
    it into a pass.
    """

    _validate_row(trainer, field="full_distribution.trainer", require_cpu=True)
    _validate_row(engine, field="full_distribution.engine", require_cpu=True)
    if trainer.shape != engine.shape:
        raise FullDistributionRefusal(
            f"full_distribution.shape: trainer={tuple(trainer.shape)} engine={tuple(engine.shape)}; "
            "both must be the same [V]"
        )

    trainer_bits = trainer.view(torch.int32)
    engine_bits = engine.view(torch.int32)
    if torch.equal(trainer_bits, engine_bits):
        return None

    unequal = trainer_bits != engine_bits
    first = int(torch.nonzero(unequal, as_tuple=False)[0, 0].item())
    trainer_u32 = _u32(trainer_bits[first])
    engine_u32 = _u32(engine_bits[first])
    return FullDistributionMismatch(
        first_token=first,
        trainer_value=float(trainer[first].item()),
        engine_value=float(engine[first].item()),
        trainer_u32=trainer_u32,
        engine_u32=engine_u32,
        mismatch_count=int(unequal.sum().item()),
        diagnostic_ulp_distance=abs(_ordered_u32(trainer_u32) - _ordered_u32(engine_u32)),
    )


_Cleanup = Callable[[], object]


class FullDistributionSession:
    """Bounded owner of both sides' exact rows for one validation transaction."""

    __slots__ = (
        "_artifacts",
        "_cleanups",
        "_expected",
        "_failure_reason",
        "_max_bytes",
        "_max_vocab",
        "_mismatches",
        "_origins",
        "_owned_bytes",
        "_state",
        "_verified_rows",
    )

    def __init__(
        self,
        expected: Iterable[RowIdentity],
        *,
        max_rows: int,
        max_vocab: int,
        max_bytes: int,
    ) -> None:
        identities = tuple(expected)
        if not identities:
            raise FullDistributionRefusal("full_distribution.expected: at least one row identity is required")
        if any(not isinstance(identity, RowIdentity) for identity in identities):
            raise TypeError("full_distribution.expected entries must be RowIdentity values")
        if len(set(identities)) != len(identities):
            raise FullDistributionRefusal("full_distribution.expected: duplicate row identities are not allowed")
        weights = {identity.weight for identity in identities}
        temperatures = {identity.temperature_fp32_bits for identity in identities}
        vocab_sizes = {identity.vocab_size for identity in identities}
        if len(weights) != 1:
            raise FullDistributionRefusal(
                "full_distribution.expected.weight: one pre-step session requires exactly one weight identity"
            )
        if len(temperatures) != 1:
            raise FullDistributionRefusal(
                "full_distribution.expected.temperature: Phase-1 requires one scoring temperature"
            )
        if len(vocab_sizes) != 1:
            raise FullDistributionRefusal(
                "full_distribution.expected.vocab_size: one model session requires one vocabulary width"
            )
        self._validate_cap("max_rows", max_rows)
        self._validate_cap("max_vocab", max_vocab)
        self._validate_cap("max_bytes", max_bytes)
        if len(identities) > max_rows:
            raise FullDistributionRefusal(
                f"full_distribution.max_rows={max_rows}; expected {len(identities)} unique rows"
            )
        self._expected = identities
        self._max_vocab = max_vocab
        self._max_bytes = max_bytes
        self._artifacts: dict[Side, dict[RowIdentity, torch.Tensor]] = {"trainer": {}, "engine": {}}
        self._origins: dict[Side, set[tuple[int, str, int]]] = {"trainer": set(), "engine": set()}
        self._owned_bytes = 0
        self._state = FullDistributionState.EMPTY
        self._failure_reason: str | None = None
        self._mismatches: tuple[tuple[RowIdentity, FullDistributionMismatch], ...] = ()
        self._verified_rows = 0
        self._cleanups: list[_Cleanup] = []

    @staticmethod
    def _validate_cap(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"full_distribution.{name} must be a positive integer")

    @property
    def state(self) -> FullDistributionState:
        return self._state

    def __enter__(self) -> Self:
        """Enter the lifecycle before arming a producer or collecting evidence."""

        self._require_state("enter", (FullDistributionState.EMPTY,))
        return self

    def __exit__(self, exc_type, exc, traceback) -> Literal[False]:
        """Release producer arms even when a producer fails before capture."""

        try:
            self.release()
        except FullDistributionRefusal:
            if exc_type is None:
                raise
        return False

    @property
    def expected(self) -> tuple[RowIdentity, ...]:
        return self._expected

    @property
    def failure_reason(self) -> str | None:
        return self._failure_reason

    @property
    def mismatch(self) -> tuple[RowIdentity, FullDistributionMismatch] | None:
        return self._mismatches[0] if self._mismatches else None

    @property
    def mismatches(self) -> tuple[tuple[RowIdentity, FullDistributionMismatch], ...]:
        return self._mismatches

    @property
    def captured_rows(self) -> int:
        return sum(len(rows) for rows in self._artifacts.values())

    @property
    def retained_bytes(self) -> int:
        return self._owned_bytes

    @property
    def verified_rows(self) -> int:
        return self._verified_rows

    def register_cleanup(self, callback: _Cleanup) -> None:
        """Register one release-time cleanup, such as disarming an engine tap."""

        self._require_state(
            "register cleanup",
            (FullDistributionState.EMPTY, FullDistributionState.CAPTURING, FullDistributionState.COMPLETE),
        )
        if not callable(callback):
            self._fail("full_distribution.cleanup: callback must be callable")
        self._cleanups.append(callback)

    def capture(self, side: Side, identity: RowIdentity, row: torch.Tensor) -> None:
        """Synchronously copy one producer-derived row into this session's CPU ownership."""

        try:
            self._require_state(
                "capture",
                (FullDistributionState.EMPTY, FullDistributionState.CAPTURING),
            )
            if side not in _SIDES:
                self._fail(f"full_distribution.side={side!r}; expected 'trainer' or 'engine'")
            if not isinstance(identity, RowIdentity):
                self._fail("full_distribution.identity: capture requires a RowIdentity")
            if identity not in self._expected:
                self._fail(f"full_distribution.identity: unexpected row {identity!r}")
            if identity in self._artifacts[side]:
                self._fail(f"full_distribution.{side}.duplicate: row {identity!r} was captured twice")

            _validate_row(row, field=f"full_distribution.{side}.source", require_cpu=False)
            if row.numel() != identity.vocab_size:
                self._fail(
                    f"full_distribution.{side}.vocab_size={row.numel()}; identity requires {identity.vocab_size}"
                )
            if row.numel() > self._max_vocab:
                self._fail(f"full_distribution.max_vocab={self._max_vocab}; {side} row has {row.numel()} tokens")
            row_bytes = row.numel() * row.element_size()
            if self._owned_bytes + row_bytes > self._max_bytes:
                self._fail(
                    f"full_distribution.max_bytes={self._max_bytes}; "
                    f"capture would own {self._owned_bytes + row_bytes} bytes"
                )

            origin = (os.getpid(), str(row.device), row.untyped_storage().data_ptr())
            other: Side = "engine" if side == "trainer" else "trainer"
            if origin in self._origins[other]:
                self._fail(
                    f"full_distribution.alias: {side} and {other} rows share producer storage "
                    f"pid={origin[0]} device={origin[1]} data_ptr={origin[2]}"
                )

            owned = row.detach().to(device="cpu", copy=True).contiguous()
            _validate_row(owned, field=f"full_distribution.{side}.artifact", require_cpu=True)
            if owned.untyped_storage().data_ptr() == row.untyped_storage().data_ptr() and row.device.type == "cpu":
                self._fail(f"full_distribution.{side}.artifact_alias: CPU capture did not create owned storage")

            self._artifacts[side][identity] = owned
            self._origins[side].add(origin)
            self._owned_bytes += row_bytes
            if all(len(self._artifacts[name]) == len(self._expected) for name in _SIDES):
                self._state = FullDistributionState.COMPLETE
            else:
                self._state = FullDistributionState.CAPTURING
        except FullDistributionRefusal as exc:
            if self._state not in (FullDistributionState.FAILED, FullDistributionState.RELEASED):
                self._mark_failed(str(exc))
            raise
        except Exception as exc:
            self._mark_failed(f"full_distribution.{side}.capture_error={type(exc).__name__}: {exc}")
            raise

    def verify(self) -> None:
        """Verify every expected pair, or terminal-fail without admitting a partial capture."""

        self._require_state(
            "verify", (FullDistributionState.EMPTY, FullDistributionState.CAPTURING, FullDistributionState.COMPLETE)
        )
        missing = {
            side: tuple(identity for identity in self._expected if identity not in self._artifacts[side])
            for side in _SIDES
        }
        if missing["trainer"] or missing["engine"]:
            self._fail(
                "full_distribution.missing: "
                f"trainer={len(missing['trainer'])} engine={len(missing['engine'])} expected={len(self._expected)}"
            )

        self._state = FullDistributionState.COMPARING
        mismatches: list[tuple[RowIdentity, FullDistributionMismatch]] = []
        try:
            for identity in self._expected:
                trainer = self._artifacts["trainer"][identity]
                engine = self._artifacts["engine"][identity]
                mismatch = compare_full_distribution(trainer, engine)
                if mismatch is not None:
                    if not isinstance(mismatch, FullDistributionMismatch):
                        raise TypeError("full_distribution.comparator must return FullDistributionMismatch or None")
                    mismatches.append((identity, mismatch))
        except Exception as exc:
            self._mark_failed(f"full_distribution.comparator_error={type(exc).__name__}: {exc}")
            raise

        if mismatches:
            self._mismatches = tuple(mismatches)
            identity, first = mismatches[0]
            self._fail(
                "full_distribution.bits: "
                f"{len(mismatches)} row(s) differ; first history={identity.history!r} "
                f"token={first.first_token} trainer=0x{first.trainer_u32:08x} "
                f"engine=0x{first.engine_u32:08x} mismatch_count={first.mismatch_count} "
                f"diagnostic_ulp_distance={first.diagnostic_ulp_distance}"
            )

        self._verified_rows = len(self._expected)
        self._state = FullDistributionState.VERIFIED

    def mark_failed(self, reason: str) -> None:
        """Terminal-fail without raising, for a producer fallback that must return its incumbent."""

        if not isinstance(reason, str) or not reason:
            reason = "full_distribution.failure: unspecified failure"
        elif not reason.startswith("full_distribution."):
            reason = f"full_distribution.failure: {reason}"
        if self._state in (FullDistributionState.FAILED, FullDistributionState.RELEASED):
            if self._failure_reason is None:
                self._failure_reason = reason
            return
        self._require_state(
            "mark failure",
            (
                FullDistributionState.EMPTY,
                FullDistributionState.CAPTURING,
                FullDistributionState.COMPLETE,
                FullDistributionState.COMPARING,
                FullDistributionState.VERIFIED,
            ),
        )
        self._mark_failed(reason)

    def release(self) -> None:
        """Clear artifacts and run registered cleanups exactly once; repeated release is safe."""

        if self._state is FullDistributionState.RELEASED:
            return
        self._clear_artifacts()
        errors = self._run_cleanups()
        self._state = FullDistributionState.RELEASED
        if errors:
            raise FullDistributionRefusal(self._failure_reason) from errors[0]

    def _run_cleanups(self) -> list[Exception]:
        """Run every cleanup once; terminal failure uses this without raising."""

        errors: list[Exception] = []
        cleanups, self._cleanups = self._cleanups, []
        for callback in reversed(cleanups):
            try:
                callback()
            except Exception as exc:  # noqa: BLE001 -- every armed owner still needs cleanup
                errors.append(exc)
        if errors and self._failure_reason is None:
            first = errors[0]
            self._failure_reason = f"full_distribution.cleanup_error={type(first).__name__}: {first}"
        return errors

    def _require_state(
        self,
        operation: str,
        allowed: tuple[FullDistributionState, ...],
    ) -> None:
        if self._state not in allowed:
            reason = f"; prior failure={self._failure_reason}" if self._failure_reason else ""
            raise FullDistributionRefusal(
                f"full_distribution.lifecycle: cannot {operation} in state={self._state.value}{reason}"
            )

    def _fail(self, reason: str) -> None:
        self._mark_failed(reason)
        raise FullDistributionRefusal(reason)

    def _mark_failed(self, reason: str) -> None:
        if self._failure_reason is None:
            self._failure_reason = reason
        self._state = FullDistributionState.FAILED
        self._clear_artifacts()
        # A failed capture can happen before the caller reaches verify_then_train.
        # Disarm producer hooks immediately so the next unrelated request cannot
        # consume stale validation context. Cleanup failures cannot rescue a gate.
        self._run_cleanups()

    def _clear_artifacts(self) -> None:
        for rows in self._artifacts.values():
            rows.clear()
        self._origins["trainer"].clear()
        self._origins["engine"].clear()
        self._owned_bytes = 0


def capture_producer_rows(
    session: FullDistributionSession,
    side: Side,
    contexts: Iterable[RowContext],
    rows: torch.Tensor,
    temperature: torch.Tensor | None,
) -> tuple[RowIdentity, ...]:
    """Build producer-derived identities and capture one actual ``[N, V]`` batch.

    ``contexts`` supplies only weight/history. ``V`` comes from ``rows`` and the
    temperature bits come from the exact producer scalar. The vLLM runtime spells
    an identity temperature as ``None``; that has the canonical fp32 bits of 1.0.
    """

    if not isinstance(session, FullDistributionSession):
        raise TypeError("full_distribution.session must be a FullDistributionSession")
    try:
        context_tuple = tuple(contexts)
        if not context_tuple or any(not isinstance(context, RowContext) for context in context_tuple):
            raise FullDistributionRefusal("full_distribution.contexts: expected at least one RowContext")
        if not isinstance(rows, torch.Tensor) or rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] == 0:
            shape = getattr(rows, "shape", None)
            raise FullDistributionRefusal(f"full_distribution.{side}.rows.shape={shape}; expected non-empty [N, V]")
        if rows.dtype is not torch.float32:
            raise FullDistributionRefusal(f"full_distribution.{side}.rows.dtype={rows.dtype}; expected torch.float32")
        if not rows.is_contiguous():
            raise FullDistributionRefusal(
                f"full_distribution.{side}.rows.contiguous=False; producer batch must be contiguous"
            )
        if len(context_tuple) != rows.shape[0]:
            raise FullDistributionRefusal(
                f"full_distribution.{side}.contexts={len(context_tuple)}; producer rows={rows.shape[0]}"
            )
        temperature_bits = 0x3F800000 if temperature is None else fp32_scalar_bits(temperature)
        identities = tuple(
            RowIdentity(
                weight=context.weight,
                history=context.history,
                temperature_fp32_bits=temperature_bits,
                vocab_size=rows.shape[1],
            )
            for context in context_tuple
        )
        for identity, row in zip(identities, rows.unbind(0), strict=True):
            session.capture(side, identity, row)
        return identities
    except Exception as exc:
        session.mark_failed(f"full_distribution.{side}.producer_capture={type(exc).__name__}: {exc}")
        raise


def verify_then_train[T](session: FullDistributionSession, training_step: Callable[[], T]) -> T:
    """Verify an already-populated session, then invoke one complete training step.

    The session does not perform captures. Artifacts and producer arms are released
    after verification and *before* training, so cleanup failure cannot be reported
    after weights have already changed. ``training_step`` must own the gradient-enabled
    forward, backward, and optimizer update; passing a bare ``optimizer.step`` does not
    satisfy this caller contract, although the generic gate cannot distinguish the two.
    Use :func:`run_full_distribution_gate` to bracket producer execution that can fail
    before capture. The session records verification cleanup, not training success; a
    ``training_step`` exception propagates to the caller.
    """

    if not isinstance(session, FullDistributionSession):
        raise TypeError("full_distribution.session must be a FullDistributionSession")
    if not callable(training_step):
        session.mark_failed("full_distribution.training_step: callback must be callable")
        try:
            session.release()
        finally:
            raise FullDistributionRefusal("full_distribution.training_step: callback must be callable")

    try:
        session.verify()
        session.release()
        if session.failure_reason is not None:
            raise FullDistributionRefusal(session.failure_reason)
    except BaseException:
        try:
            session.release()
        except FullDistributionRefusal:
            pass
        raise
    return training_step()


def run_full_distribution_gate[T](
    session: FullDistributionSession,
    collect_evidence: Callable[[], object],
    training_step: Callable[[], T],
) -> T:
    """Run no-grad comparison first, then one complete gradient-enabled training step.

    ``collect_evidence`` runs under local ``torch.no_grad()`` while it arms/calls
    producers and captures every expected engine and trainer row. A remote trainer
    producer must establish the same no-grad condition in its own process. The
    surrounding session context guarantees disarm/release even if collection fails
    before the first capture. The gate invokes ``training_step`` only after that
    context has exited successfully.
    """

    if not isinstance(session, FullDistributionSession):
        raise TypeError("full_distribution.session must be a FullDistributionSession")
    if not callable(collect_evidence):
        session.mark_failed("full_distribution.collect_evidence: callback must be callable")
        session.release()
        raise FullDistributionRefusal("full_distribution.collect_evidence: callback must be callable")
    if not callable(training_step):
        session.mark_failed("full_distribution.training_step: callback must be callable")
        session.release()
        raise FullDistributionRefusal("full_distribution.training_step: callback must be callable")
    if session.state is not FullDistributionState.EMPTY:
        state = session.state.value
        session.mark_failed(f"full_distribution.lifecycle: complete coordinator requires state=empty, got {state}")
        session.release()
        raise FullDistributionRefusal(
            f"full_distribution.lifecycle: complete coordinator requires state=empty, got {state}"
        )
    with session:
        try:
            with torch.no_grad():
                collect_evidence()
        except Exception as exc:
            session.mark_failed(f"full_distribution.collect_evidence_error={type(exc).__name__}: {exc}")
            raise
        session.verify()
    return training_step()


__all__ = [
    "FullDistributionMismatch",
    "FullDistributionRefusal",
    "FullDistributionSession",
    "FullDistributionState",
    "RowContext",
    "RowIdentity",
    "Side",
    "WeightIdentity",
    "WeightIdentityKind",
    "capture_producer_rows",
    "compare_full_distribution",
    "fp32_scalar_bits",
    "run_full_distribution_gate",
    "verify_then_train",
]
