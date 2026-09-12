"""Bounded primitives for an exact full-distribution verification transaction.

The model worker owns the engine manifest and exported row chunks.  A separate
comparison owner accepts those chunks, returns exact release receipts, compares
trainer rows bit-for-bit, and invokes a complete training callback only after all
acknowledgements and local cleanup succeed.  Request token ledgers are stored once;
occurrences refer to absolute offsets and never carry copied history prefixes.
"""

from __future__ import annotations

import math
import struct
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Never

import torch

from .full_distribution import FullDistributionRefusal, WeightIdentity, compare_full_distribution

_U32_MASK = (1 << 32) - 1
_FP32_BYTES = 4


def _nonempty(field: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")


def _nonnegative(field: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")


def _positive(field: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _u32(field: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U32_MASK:
        raise ValueError(f"{field} must be an unsigned 32-bit integer")


def _temperature(bits: object) -> None:
    _u32("full_distribution.transaction.temperature_fp32_bits", bits)
    value = struct.unpack("!f", struct.pack("!I", bits))[0]
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("full_distribution.transaction.temperature must be finite positive fp32")


def _tokens(field: str, values: object) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{field} must be an exact tuple of integer token ids")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field} must be an exact tuple of integer token ids")
        if not 0 <= value <= _U32_MASK:
            raise ValueError(f"{field} token ids must be unsigned 32-bit integers")


def _rows(value: object, *, field: str, count: int) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise FullDistributionRefusal(f"{field}.type={type(value).__name__}; expected torch.Tensor")
    if value.dtype is not torch.float32:
        raise FullDistributionRefusal(f"{field}.dtype={value.dtype}; expected torch.float32")
    if value.device.type != "cpu":
        raise FullDistributionRefusal(f"{field}.device={value.device}; expected CPU transport")
    if value.ndim != 2 or not value.shape[0] or not value.shape[1]:
        raise FullDistributionRefusal(f"{field}.shape={tuple(value.shape)}; expected non-empty [N,V]")
    if value.shape[0] != count:
        raise FullDistributionRefusal(f"{field}.rows={value.shape[0]}; occurrences={count}")
    if not value.is_contiguous():
        raise FullDistributionRefusal(f"{field}.contiguous=False")
    if not bool(torch.isfinite(value).all().item()):
        raise FullDistributionRefusal(f"{field}.finite=False")
    return value


def _occurrences(field: str, values: object) -> tuple[RowOccurrence, ...]:
    if not isinstance(values, tuple) or any(not isinstance(item, RowOccurrence) for item in values):
        raise TypeError(f"{field} must be a tuple of RowOccurrence values")
    if not values:
        raise ValueError(f"{field} must not be empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{field} contains duplicate occurrences")
    return values


def _row_bits(row: torch.Tensor, token: int) -> int:
    return int(row.view(torch.int32)[token].item()) & _U32_MASK


@dataclass(frozen=True, order=True)
class TransactionKey:
    id: str
    process_incarnation: str
    generation: int

    def __post_init__(self) -> None:
        _nonempty("full_distribution.transaction.id", self.id)
        _nonempty("full_distribution.transaction.process_incarnation", self.process_incarnation)
        _positive("full_distribution.transaction.generation", self.generation)

    @property
    def transaction_id(self) -> str:
        return self.id


@dataclass(frozen=True, order=True)
class RowOccurrence:
    request_id: str
    absolute_position: int

    def __post_init__(self) -> None:
        _nonempty("full_distribution.transaction.request_id", self.request_id)
        _nonnegative("full_distribution.transaction.absolute_position", self.absolute_position)


@dataclass(frozen=True)
class RequestLedger:
    request_id: str
    token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        _nonempty("full_distribution.transaction.request_id", self.request_id)
        _tokens("full_distribution.transaction.ledger.token_ids", self.token_ids)
        if not self.token_ids:
            raise ValueError("full_distribution.transaction.ledger.token_ids must not be empty")

    def action(self, occurrence: RowOccurrence) -> int:
        if occurrence.request_id != self.request_id:
            raise FullDistributionRefusal("full_distribution.transaction.ledger request mismatch")
        if occurrence.absolute_position >= len(self.token_ids):
            raise FullDistributionRefusal(
                f"full_distribution.transaction.position={occurrence.absolute_position}; "
                f"ledger_tokens={len(self.token_ids)}"
            )
        return self.token_ids[occurrence.absolute_position]

    def history(self, occurrence: RowOccurrence) -> tuple[int, ...]:
        self.action(occurrence)
        return self.token_ids[: occurrence.absolute_position]


@dataclass(frozen=True)
class EngineOccurrence:
    occurrence: RowOccurrence
    sampled_token_id: int
    sampled_logprob_bits: int

    def __post_init__(self) -> None:
        if not isinstance(self.occurrence, RowOccurrence):
            raise TypeError("full_distribution.transaction.engine_occurrence requires RowOccurrence")
        _nonnegative("full_distribution.transaction.sampled_token_id", self.sampled_token_id)
        _u32("full_distribution.transaction.sampled_logprob_bits", self.sampled_logprob_bits)


@dataclass(frozen=True)
class EngineManifest:
    key: TransactionKey
    weight: WeightIdentity
    ledgers: tuple[RequestLedger, ...]
    occurrences: tuple[EngineOccurrence, ...]
    temperature_fp32_bits: int
    vocab_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.key, TransactionKey):
            raise TypeError("full_distribution.transaction.engine_manifest.key must be TransactionKey")
        if not isinstance(self.weight, WeightIdentity):
            raise TypeError("full_distribution.transaction.engine_manifest.weight must be WeightIdentity")
        if not isinstance(self.ledgers, tuple) or any(not isinstance(item, RequestLedger) for item in self.ledgers):
            raise TypeError("full_distribution.transaction.engine_manifest.ledgers must be RequestLedger values")
        if not self.ledgers:
            raise ValueError("full_distribution.transaction.engine_manifest requires ledgers")
        if len({item.request_id for item in self.ledgers}) != len(self.ledgers):
            raise ValueError("full_distribution.transaction.engine_manifest has duplicate ledgers")
        if not isinstance(self.occurrences, tuple) or any(
            not isinstance(item, EngineOccurrence) for item in self.occurrences
        ):
            raise TypeError("full_distribution.transaction.engine_manifest.occurrences must be EngineOccurrence values")
        if not self.occurrences:
            raise ValueError("full_distribution.transaction.engine_manifest requires occurrences")
        keys = tuple(item.occurrence for item in self.occurrences)
        if len(set(keys)) != len(keys):
            raise ValueError("full_distribution.transaction.engine_manifest has duplicate occurrences")
        _temperature(self.temperature_fp32_bits)
        _positive("full_distribution.transaction.engine_manifest.vocab_size", self.vocab_size)
        ledgers = {item.request_id: item for item in self.ledgers}
        occurrence_request_ids = {item.occurrence.request_id for item in self.occurrences}
        if set(ledgers) != occurrence_request_ids:
            raise ValueError(
                "full_distribution.transaction.engine_manifest ledger request ids must exactly match "
                "occurrence request ids"
            )
        for item in self.occurrences:
            ledger = ledgers.get(item.occurrence.request_id)
            if ledger is None:
                raise ValueError("full_distribution.transaction.engine occurrence lacks a ledger")
            if item.sampled_token_id >= self.vocab_size:
                raise ValueError("full_distribution.transaction.engine sampled token is outside vocab")
            if ledger.action(item.occurrence) != item.sampled_token_id:
                raise ValueError("full_distribution.transaction.engine action disagrees with ledger")
        for request_id, ledger in ledgers.items():
            positions = sorted(
                item.occurrence.absolute_position
                for item in self.occurrences
                if item.occurrence.request_id == request_id
            )
            expected = list(range(positions[0], len(ledger.token_ids)))
            if positions != expected:
                raise ValueError(
                    "full_distribution.transaction.engine_manifest positions must be a contiguous suffix "
                    f"for request={request_id!r}; positions={positions} expected={expected}"
                )


@dataclass(frozen=True)
class TrainerManifest:
    """Trainer-derived token ledgers submitted once, before any row chunks."""

    key: TransactionKey
    ledgers: tuple[RequestLedger, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, TransactionKey):
            raise TypeError("full_distribution.transaction.trainer_manifest.key must be TransactionKey")
        if not isinstance(self.ledgers, tuple) or any(not isinstance(item, RequestLedger) for item in self.ledgers):
            raise TypeError("full_distribution.transaction.trainer_manifest.ledgers must be RequestLedger values")
        if not self.ledgers:
            raise ValueError("full_distribution.transaction.trainer_manifest requires ledgers")
        if len({item.request_id for item in self.ledgers}) != len(self.ledgers):
            raise ValueError("full_distribution.transaction.trainer_manifest has duplicate ledgers")


class Disposition(str, Enum):
    TRAIN = "train"
    MASKED = "masked"
    DISCARDED = "discarded"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class RowDisposition:
    occurrence: RowOccurrence
    kind: Disposition
    rollout_logprob_bits: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.occurrence, RowOccurrence) or not isinstance(self.kind, Disposition):
            raise TypeError("full_distribution.transaction.disposition has invalid types")
        if self.kind is Disposition.TRAIN:
            _u32("full_distribution.transaction.rollout_logprob_bits", self.rollout_logprob_bits)
        elif self.rollout_logprob_bits is not None:
            raise ValueError("rollout_logprob_bits is present only for TRAIN occurrences")


@dataclass(frozen=True)
class SealedManifest:
    engine_manifest: EngineManifest
    dispositions: tuple[RowDisposition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.engine_manifest, EngineManifest):
            raise TypeError("full_distribution.transaction.sealed_manifest requires EngineManifest")
        if not isinstance(self.dispositions, tuple) or any(
            not isinstance(item, RowDisposition) for item in self.dispositions
        ):
            raise TypeError("full_distribution.transaction.sealed_manifest requires disposition tuple")
        if not self.dispositions:
            raise ValueError("full_distribution.transaction.sealed_manifest requires dispositions")
        if len({item.occurrence for item in self.dispositions}) != len(self.dispositions):
            raise ValueError("full_distribution.transaction.sealed_manifest has duplicate dispositions")
        engine = {item.occurrence: item for item in self.engine_manifest.occurrences}
        dispositions = {item.occurrence: item for item in self.dispositions}
        if set(engine).difference(dispositions):
            raise ValueError("full_distribution.transaction.coverage has missing dispositions")
        for occurrence, disposition in dispositions.items():
            engine_item = engine.get(occurrence)
            if engine_item is None:
                if disposition.kind is not Disposition.SYNTHETIC:
                    raise ValueError("only SYNTHETIC may lack an engine occurrence")
                continue
            if disposition.kind is Disposition.SYNTHETIC:
                raise ValueError("SYNTHETIC may not have an engine occurrence")
            if disposition.kind is Disposition.TRAIN and (
                disposition.rollout_logprob_bits != engine_item.sampled_logprob_bits
            ):
                raise ValueError("full_distribution.transaction.rollout_sampled_link mismatch")
        if not any(item.kind is Disposition.TRAIN for item in self.dispositions):
            raise ValueError("full_distribution.transaction requires at least one TRAIN occurrence")

    @property
    def key(self) -> TransactionKey:
        return self.engine_manifest.key


def _chunk_header(
    *,
    field: str,
    key: object,
    chunk_index: object,
    weight: object,
    temperature_fp32_bits: object,
    occurrences: object,
    rows: object,
) -> torch.Tensor:
    if not isinstance(key, TransactionKey):
        raise TypeError(f"{field}.key must be TransactionKey")
    _nonnegative(f"{field}.chunk_index", chunk_index)
    if not isinstance(weight, WeightIdentity):
        raise TypeError(f"{field}.weight must be WeightIdentity")
    _temperature(temperature_fp32_bits)
    typed_occurrences = _occurrences(f"{field}.occurrences", occurrences)
    return _rows(rows, field=f"{field}.rows", count=len(typed_occurrences))


@dataclass(frozen=True)
class EngineRowChunk:
    key: TransactionKey
    chunk_index: int
    weight: WeightIdentity
    temperature_fp32_bits: int
    occurrences: tuple[RowOccurrence, ...]
    rows: torch.Tensor

    def __post_init__(self) -> None:
        _chunk_header(
            field="full_distribution.transaction.engine_chunk",
            key=self.key,
            chunk_index=self.chunk_index,
            weight=self.weight,
            temperature_fp32_bits=self.temperature_fp32_bits,
            occurrences=self.occurrences,
            rows=self.rows,
        )


@dataclass(frozen=True)
class TrainerRowChunk:
    key: TransactionKey
    chunk_index: int
    weight: WeightIdentity
    temperature_fp32_bits: int
    occurrences: tuple[RowOccurrence, ...]
    rows: torch.Tensor
    sampled_token_ids: tuple[int, ...]
    sampled_logprob_bits: tuple[int, ...]

    def __post_init__(self) -> None:
        rows = _chunk_header(
            field="full_distribution.transaction.trainer_chunk",
            key=self.key,
            chunk_index=self.chunk_index,
            weight=self.weight,
            temperature_fp32_bits=self.temperature_fp32_bits,
            occurrences=self.occurrences,
            rows=self.rows,
        )
        count = len(self.occurrences)
        if not isinstance(self.sampled_token_ids, tuple) or len(self.sampled_token_ids) != count:
            raise TypeError("trainer_chunk.sampled_token_ids must contain one integer per occurrence")
        if not isinstance(self.sampled_logprob_bits, tuple) or len(self.sampled_logprob_bits) != count:
            raise TypeError("trainer_chunk.sampled_logprob_bits must contain one integer per occurrence")
        for token in self.sampled_token_ids:
            _nonnegative("full_distribution.transaction.trainer.sampled_token_id", token)
            if token >= rows.shape[1]:
                raise ValueError("full_distribution.transaction.trainer sampled token is outside vocab")
        for bits in self.sampled_logprob_bits:
            _u32("full_distribution.transaction.trainer.sampled_logprob_bits", bits)


def _release_record(*, field: str, key: object, chunk_index: object, occurrences: object, row_bytes: object) -> None:
    if not isinstance(key, TransactionKey):
        raise TypeError(f"{field}.key must be TransactionKey")
    _nonnegative(f"{field}.chunk_index", chunk_index)
    _occurrences(f"{field}.occurrences", occurrences)
    typed_row_bytes = _positive(f"{field}.row_bytes", row_bytes)
    if typed_row_bytes % _FP32_BYTES:
        raise ValueError(f"{field}.row_bytes must be a multiple of {_FP32_BYTES}")


@dataclass(frozen=True)
class ChunkReceipt:
    key: TransactionKey
    chunk_index: int
    occurrences: tuple[RowOccurrence, ...]
    row_bytes: int

    def __post_init__(self) -> None:
        _release_record(
            field="full_distribution.transaction.chunk_receipt",
            key=self.key,
            chunk_index=self.chunk_index,
            occurrences=self.occurrences,
            row_bytes=self.row_bytes,
        )

    @property
    def rows_received(self) -> int:
        return len(self.occurrences)


@dataclass(frozen=True)
class ReleaseAcknowledgement:
    key: TransactionKey
    chunk_index: int
    occurrences: tuple[RowOccurrence, ...]
    row_bytes: int

    def __post_init__(self) -> None:
        _release_record(
            field="full_distribution.transaction.release_acknowledgement",
            key=self.key,
            chunk_index=self.chunk_index,
            occurrences=self.occurrences,
            row_bytes=self.row_bytes,
        )

    @classmethod
    def from_receipt(cls, receipt: ChunkReceipt) -> ReleaseAcknowledgement:
        if not isinstance(receipt, ChunkReceipt):
            raise TypeError("release acknowledgement requires ChunkReceipt")
        return cls(receipt.key, receipt.chunk_index, receipt.occurrences, receipt.row_bytes)


@dataclass(frozen=True)
class WorkerReleaseProof:
    """Proof that the engine worker ended this exact sealed transaction cleanly."""

    key: TransactionKey
    sealed_manifest: SealedManifest
    acknowledgements: tuple[ReleaseAcknowledgement, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.key, TransactionKey) or not isinstance(self.sealed_manifest, SealedManifest):
            raise TypeError("full_distribution.transaction.worker_release has invalid identity")
        if self.sealed_manifest.key != self.key:
            raise ValueError("full_distribution.transaction.worker_release manifest key mismatch")
        if not isinstance(self.acknowledgements, tuple) or any(
            not isinstance(item, ReleaseAcknowledgement) for item in self.acknowledgements
        ):
            raise TypeError("full_distribution.transaction.worker_release acknowledgements have invalid type")
        if any(item.key != self.key for item in self.acknowledgements):
            raise ValueError("full_distribution.transaction.worker_release acknowledgement key mismatch")
        indices = tuple(item.chunk_index for item in self.acknowledgements)
        if len(set(indices)) != len(indices):
            raise ValueError("full_distribution.transaction.worker_release has duplicate acknowledgements")


@dataclass(frozen=True)
class VerificationReceipt:
    key: TransactionKey
    weight: WeightIdentity
    temperature_fp32_bits: int
    vocab_size: int
    engine_occurrences: tuple[RowOccurrence, ...]
    train_occurrences: tuple[RowOccurrence, ...]
    masked_occurrences: tuple[RowOccurrence, ...]
    discarded_occurrences: tuple[RowOccurrence, ...]
    synthetic_occurrences: tuple[RowOccurrence, ...]
    ledger_token_ids: int
    captured_engine_bytes: int
    verified_engine_bytes: int
    chunks: tuple[ChunkReceipt, ...]
    release_acknowledgements: tuple[ReleaseAcknowledgement, ...]

    @property
    def transaction_id(self) -> str:
        return self.key.id

    @property
    def verified_rows(self) -> int:
        return len(self.train_occurrences)


class TransactionState(str, Enum):
    NEW = "new"
    SEALED = "sealed"
    ACTIVE = "active"
    FINALIZING = "finalizing"
    FAILED = "failed"
    RELEASED = "released"
    CONSUMED = "consumed"


@dataclass(frozen=True)
class _EngineRow:
    chunk_index: int
    row: torch.Tensor


class FullDistributionTransaction:
    """Thread-safe comparison owner for one bounded, single-use transaction."""

    def __init__(
        self,
        key: TransactionKey,
        *,
        expected_rows: int,
        expected_vocab: int,
        expected_token_ids: int,
        max_rows: int,
        max_vocab: int,
        max_token_ids: int,
        max_bytes: int,
    ) -> None:
        if not isinstance(key, TransactionKey):
            raise TypeError("full_distribution.transaction.key must be TransactionKey")
        values = (
            ("expected_rows", expected_rows),
            ("expected_vocab", expected_vocab),
            ("expected_token_ids", expected_token_ids),
            ("max_rows", max_rows),
            ("max_vocab", max_vocab),
            ("max_token_ids", max_token_ids),
            ("max_bytes", max_bytes),
        )
        for name, value in values:
            _positive(f"full_distribution.transaction.{name}", value)
        if expected_rows > max_rows:
            raise FullDistributionRefusal(
                f"full_distribution.transaction.preflight.expected_rows={expected_rows}; max_rows={max_rows}"
            )
        if expected_vocab > max_vocab:
            raise FullDistributionRefusal(
                f"full_distribution.transaction.preflight.expected_vocab={expected_vocab}; max_vocab={max_vocab}"
            )
        if expected_token_ids > max_token_ids:
            raise FullDistributionRefusal(
                "full_distribution.transaction.preflight.expected_token_ids="
                f"{expected_token_ids}; max_token_ids={max_token_ids}"
            )
        expected_bytes = expected_rows * expected_vocab * _FP32_BYTES + expected_token_ids * _FP32_BYTES
        if expected_bytes > max_bytes:
            raise FullDistributionRefusal(
                f"full_distribution.transaction.preflight.expected_bytes={expected_bytes}; max_bytes={max_bytes}"
            )

        self.key = key
        self._expected_rows = expected_rows
        self._expected_vocab = expected_vocab
        self._expected_token_ids = expected_token_ids
        self._max_rows = max_rows
        self._max_vocab = max_vocab
        self._max_token_ids = max_token_ids
        self._max_bytes = max_bytes
        self._lock = threading.RLock()
        self._state = TransactionState.NEW
        self._failure_reason: str | None = None
        self._manifest: SealedManifest | None = None
        self._engine_rows: dict[RowOccurrence, _EngineRow] = {}
        self._received_occurrences: set[RowOccurrence] = set()
        self._verified_occurrences: set[RowOccurrence] = set()
        self._chunk_receipts: dict[int, ChunkReceipt] = {}
        self._acknowledgements: dict[int, ReleaseAcknowledgement] = {}
        self._worker_release_proof: WorkerReleaseProof | None = None
        self._verified_chunks: set[int] = set()
        self._ledger_bytes = 0
        self._row_bytes = 0
        self._cleanups: list[Callable[[], object]] = []
        self._receipt: VerificationReceipt | None = None

    @property
    def transaction_id(self) -> str:
        return self.key.id

    @property
    def state(self) -> TransactionState:
        with self._lock:
            return self._state

    @property
    def failure_reason(self) -> str | None:
        with self._lock:
            return self._failure_reason

    @property
    def receipt(self) -> VerificationReceipt | None:
        with self._lock:
            return self._receipt

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._ledger_bytes + self._row_bytes

    @property
    def retained_row_bytes(self) -> int:
        with self._lock:
            return self._row_bytes

    @property
    def pending_engine_rows(self) -> int:
        with self._lock:
            return len(self._engine_rows)

    @property
    def captured_engine_rows(self) -> int:
        with self._lock:
            return 0 if self._manifest is None else len(self._manifest.engine_manifest.occurrences)

    @property
    def verified_rows(self) -> int:
        with self._lock:
            return self._receipt.verified_rows if self._receipt is not None else len(self._verified_occurrences)

    def register_cleanup(self, callback: Callable[[], object]) -> None:
        with self._lock:
            self._require_state_locked(
                "register cleanup", (TransactionState.NEW, TransactionState.SEALED, TransactionState.ACTIVE)
            )
            if not callable(callback):
                self._reject_locked("full_distribution.transaction.cleanup callback must be callable")
            self._cleanups.append(callback)

    def seal(
        self,
        manifest: SealedManifest,
        caller_dispositions: tuple[RowDisposition, ...],
        trainer_manifest: TrainerManifest,
    ) -> None:
        """Join engine, caller-disposition, and trainer-ledger evidence once."""

        with self._lock:
            self._require_state_locked("seal", (TransactionState.NEW,))
            try:
                if not isinstance(manifest, SealedManifest):
                    self._reject_locked("full_distribution.transaction.seal expected SealedManifest")
                self._require_key_locked(manifest.key)
                if not isinstance(caller_dispositions, tuple) or any(
                    not isinstance(item, RowDisposition) for item in caller_dispositions
                ):
                    self._reject_locked("full_distribution.transaction.caller_dispositions has invalid type")
                if caller_dispositions != manifest.dispositions:
                    self._reject_locked(
                        "full_distribution.transaction.caller_dispositions disagree with sealed manifest"
                    )
                if not isinstance(trainer_manifest, TrainerManifest):
                    self._reject_locked("full_distribution.transaction.trainer_manifest has invalid type")
                self._require_key_locked(trainer_manifest.key)
                engine = manifest.engine_manifest
                engine_ledgers = {item.request_id: item for item in engine.ledgers}
                trainer_ledgers = {item.request_id: item for item in trainer_manifest.ledgers}
                train_request_ids = {
                    item.occurrence.request_id for item in manifest.dispositions if item.kind is Disposition.TRAIN
                }
                if set(trainer_ledgers) != train_request_ids:
                    self._reject_locked(
                        "full_distribution.transaction.trainer_ledger request ids disagree with TRAIN occurrences"
                    )
                for request_id, trainer_ledger in trainer_ledgers.items():
                    if trainer_ledger != engine_ledgers[request_id]:
                        self._reject_locked(
                            "full_distribution.transaction.trainer_ledger token ids disagree for "
                            f"request={request_id!r}"
                        )
                actual_rows = len(manifest.dispositions)
                engine_rows = len(engine.occurrences)
                token_ids = sum(len(item.token_ids) for item in engine.ledgers)
                if actual_rows > self._expected_rows:
                    self._reject_locked(
                        f"full_distribution.transaction.rows_underreported: actual={actual_rows} "
                        f"expected_bound={self._expected_rows}"
                    )
                if actual_rows > self._max_rows:
                    self._reject_locked(
                        f"full_distribution.transaction.max_rows={self._max_rows}; actual={actual_rows}"
                    )
                if engine.vocab_size > self._expected_vocab:
                    self._reject_locked(
                        f"full_distribution.transaction.vocab_underreported: actual={engine.vocab_size} "
                        f"expected_bound={self._expected_vocab}"
                    )
                if engine.vocab_size > self._max_vocab:
                    self._reject_locked(
                        f"full_distribution.transaction.max_vocab={self._max_vocab}; actual={engine.vocab_size}"
                    )
                if token_ids > self._expected_token_ids:
                    self._reject_locked(
                        f"full_distribution.transaction.token_ids_underreported: actual={token_ids} "
                        f"expected_bound={self._expected_token_ids}"
                    )
                if token_ids > self._max_token_ids:
                    self._reject_locked(
                        f"full_distribution.transaction.max_token_ids={self._max_token_ids}; actual={token_ids}"
                    )
                required_bytes = engine_rows * engine.vocab_size * _FP32_BYTES + token_ids * _FP32_BYTES
                if required_bytes > self._max_bytes:
                    self._reject_locked(
                        f"full_distribution.transaction.max_bytes={self._max_bytes}; actual={required_bytes}"
                    )
                self._manifest = manifest
                self._ledger_bytes = token_ids * _FP32_BYTES
                self._state = TransactionState.SEALED
            except FullDistributionRefusal:
                raise
            except Exception as exc:
                self._reject_locked(f"full_distribution.transaction.seal_error={type(exc).__name__}: {exc}", cause=exc)

    def accept_engine_chunk(self, chunk: EngineRowChunk) -> ChunkReceipt:
        """Own one engine chunk and return the exact worker-release receipt."""

        with self._lock:
            self._require_state_locked("accept engine chunk", (TransactionState.SEALED, TransactionState.ACTIVE))
            try:
                if self._worker_release_proof is not None:
                    self._reject_locked("full_distribution.transaction.engine_chunk arrived after worker release")
                if not isinstance(chunk, EngineRowChunk):
                    self._reject_locked("full_distribution.transaction.engine_chunk has invalid type")
                manifest = self._require_manifest_locked()
                self._check_chunk_identity_locked(
                    chunk.key,
                    chunk.weight,
                    chunk.temperature_fp32_bits,
                    int(chunk.rows.shape[1]),
                    "engine",
                )
                if chunk.chunk_index in self._chunk_receipts:
                    self._reject_locked(f"full_distribution.transaction.engine_duplicate_chunk={chunk.chunk_index}")
                duplicates = set(chunk.occurrences).intersection(self._received_occurrences)
                if duplicates:
                    self._reject_locked(
                        f"full_distribution.transaction.engine_duplicate_occurrence={min(duplicates)!r}"
                    )
                dispositions = {item.occurrence: item for item in manifest.dispositions}
                engine_semantics = {item.occurrence: item for item in manifest.engine_manifest.occurrences}
                for occurrence in chunk.occurrences:
                    disposition = dispositions.get(occurrence)
                    if disposition is None or disposition.kind is not Disposition.TRAIN:
                        kind = None if disposition is None else disposition.kind.value
                        self._reject_locked(
                            f"full_distribution.transaction.engine_chunk_coverage: {occurrence!r} disposition={kind!r}"
                        )
                incoming_bytes = chunk.rows.numel() * chunk.rows.element_size()
                retained = self._ledger_bytes + self._row_bytes + incoming_bytes
                if retained > self._max_bytes:
                    self._reject_locked(
                        f"full_distribution.transaction.max_bytes={self._max_bytes}; retained={retained}"
                    )
                if len(self._received_occurrences) + len(chunk.occurrences) > self._max_rows:
                    self._reject_locked("full_distribution.transaction.engine rows exceed max_rows")

                owned = chunk.rows.detach().clone(memory_format=torch.contiguous_format)
                staged: dict[RowOccurrence, _EngineRow] = {}
                for occurrence, row in zip(chunk.occurrences, owned.unbind(0), strict=True):
                    semantics = engine_semantics[occurrence]
                    actual_bits = _row_bits(row, semantics.sampled_token_id)
                    if actual_bits != semantics.sampled_logprob_bits:
                        self._reject_locked(
                            "full_distribution.transaction.engine_sampled_link: "
                            f"{occurrence!r} row=0x{actual_bits:08x} "
                            f"manifest=0x{semantics.sampled_logprob_bits:08x}"
                        )
                    staged[occurrence] = _EngineRow(chunk.chunk_index, row)
                receipt = ChunkReceipt(chunk.key, chunk.chunk_index, chunk.occurrences, incoming_bytes)
                self._engine_rows.update(staged)
                self._received_occurrences.update(chunk.occurrences)
                self._chunk_receipts[chunk.chunk_index] = receipt
                self._row_bytes += incoming_bytes
                self._state = TransactionState.ACTIVE
                return receipt
            except FullDistributionRefusal:
                raise
            except Exception as exc:
                self._reject_locked(
                    f"full_distribution.transaction.engine_chunk_error={type(exc).__name__}: {exc}", cause=exc
                )

    def acknowledge_release(self, acknowledgement: ReleaseAcknowledgement) -> None:
        """Record proof that the worker released one exact exported chunk."""

        with self._lock:
            self._require_state_locked("acknowledge release", (TransactionState.SEALED, TransactionState.ACTIVE))
            try:
                if self._worker_release_proof is not None:
                    self._reject_locked("full_distribution.transaction.release_ack arrived after worker release")
                if not isinstance(acknowledgement, ReleaseAcknowledgement):
                    self._reject_locked("full_distribution.transaction.release_ack has invalid type")
                self._require_key_locked(acknowledgement.key)
                receipt = self._chunk_receipts.get(acknowledgement.chunk_index)
                if receipt is None:
                    self._reject_locked(
                        f"full_distribution.transaction.release_ack unknown chunk={acknowledgement.chunk_index}"
                    )
                if acknowledgement.chunk_index in self._acknowledgements:
                    self._reject_locked(
                        f"full_distribution.transaction.release_ack duplicate chunk={acknowledgement.chunk_index}"
                    )
                if acknowledgement != ReleaseAcknowledgement.from_receipt(receipt):
                    self._reject_locked(
                        f"full_distribution.transaction.release_ack mismatch chunk={acknowledgement.chunk_index}"
                    )
                self._acknowledgements[acknowledgement.chunk_index] = acknowledgement
                self._state = TransactionState.ACTIVE
            except FullDistributionRefusal:
                raise
            except Exception as exc:
                self._reject_locked(
                    f"full_distribution.transaction.release_ack_error={type(exc).__name__}: {exc}", cause=exc
                )

    def confirm_worker_release(self, proof: WorkerReleaseProof) -> None:
        """Require the worker's final clean-release proof before authorization."""

        with self._lock:
            self._require_state_locked("confirm worker release", (TransactionState.SEALED, TransactionState.ACTIVE))
            try:
                if not isinstance(proof, WorkerReleaseProof):
                    self._reject_locked("full_distribution.transaction.worker_release has invalid type")
                self._require_key_locked(proof.key)
                manifest = self._require_manifest_locked()
                if proof.sealed_manifest != manifest:
                    self._reject_locked("full_distribution.transaction.worker_release manifest mismatch")
                if self._worker_release_proof is not None:
                    self._reject_locked("full_distribution.transaction.worker_release duplicate proof")
                expected = self._acknowledgements
                actual = {item.chunk_index: item for item in proof.acknowledgements}
                if actual != expected or set(expected) != set(self._chunk_receipts):
                    self._reject_locked("full_distribution.transaction.worker_release acknowledgements mismatch")
                self._worker_release_proof = proof
                self._state = TransactionState.ACTIVE
            except FullDistributionRefusal:
                raise
            except Exception as exc:
                self._reject_locked(
                    f"full_distribution.transaction.worker_release_error={type(exc).__name__}: {exc}",
                    cause=exc,
                )

    def verify_trainer_chunk(self, chunk: TrainerRowChunk) -> None:
        """Compare one engine chunk in any row order and release it immediately."""

        with self._lock:
            self._require_state_locked("verify trainer chunk", (TransactionState.SEALED, TransactionState.ACTIVE))
            try:
                self._verify_trainer_chunk_locked(chunk)
            except FullDistributionRefusal:
                raise
            except Exception as exc:
                self._reject_locked(
                    f"full_distribution.transaction.trainer_chunk_error={type(exc).__name__}: {exc}", cause=exc
                )

    def _verify_trainer_chunk_locked(self, chunk: TrainerRowChunk) -> None:
        if not isinstance(chunk, TrainerRowChunk):
            self._reject_locked("full_distribution.transaction.trainer_chunk has invalid type")
        manifest = self._require_manifest_locked()
        self._check_chunk_identity_locked(
            chunk.key,
            chunk.weight,
            chunk.temperature_fp32_bits,
            int(chunk.rows.shape[1]),
            "trainer",
        )
        receipt = self._chunk_receipts.get(chunk.chunk_index)
        if receipt is None:
            self._reject_locked(f"full_distribution.transaction.trainer_before_engine chunk={chunk.chunk_index}")
        if chunk.chunk_index in self._verified_chunks:
            self._reject_locked(f"full_distribution.transaction.trainer_duplicate_chunk={chunk.chunk_index}")
        if set(chunk.occurrences) != set(receipt.occurrences):
            self._reject_locked(
                f"full_distribution.transaction.trainer_chunk_coverage mismatch chunk={chunk.chunk_index}"
            )
        semantics_by_occurrence = {item.occurrence: item for item in manifest.engine_manifest.occurrences}
        for occurrence, trainer_row, token, sampled_bits in zip(
            chunk.occurrences,
            chunk.rows.detach().unbind(0),
            chunk.sampled_token_ids,
            chunk.sampled_logprob_bits,
            strict=True,
        ):
            engine_row = self._engine_rows.get(occurrence)
            if engine_row is None:
                self._reject_locked(f"full_distribution.transaction.trainer missing engine row={occurrence!r}")
            semantics = semantics_by_occurrence[occurrence]
            if token != semantics.sampled_token_id:
                self._reject_locked(f"full_distribution.transaction.trainer_action mismatch={occurrence!r}")
            actual_bits = _row_bits(trainer_row, token)
            if actual_bits != sampled_bits:
                self._reject_locked(
                    "full_distribution.transaction.trainer_sampled_link: "
                    f"{occurrence!r} row=0x{actual_bits:08x} scalar=0x{sampled_bits:08x}"
                )
            mismatch = compare_full_distribution(trainer_row, engine_row.row)
            if mismatch is not None:
                self._reject_locked(
                    "full_distribution.transaction.bits: "
                    f"{occurrence!r} token={mismatch.first_token} "
                    f"trainer=0x{mismatch.trainer_u32:08x} engine=0x{mismatch.engine_u32:08x} "
                    f"mismatch_count={mismatch.mismatch_count}"
                )
        for occurrence in receipt.occurrences:
            self._engine_rows.pop(occurrence)
        self._row_bytes -= receipt.row_bytes
        self._verified_occurrences.update(receipt.occurrences)
        self._verified_chunks.add(chunk.chunk_index)
        self._state = TransactionState.ACTIVE

    def compare_and_release[T](
        self,
        trainer_chunks: Iterable[TrainerRowChunk],
        training_step: Callable[[VerificationReceipt], T],
    ) -> T:
        """Verify all rows, clean up, then run one complete training step exactly once.

        Every trainer chunk must come from the pre-update no-grad forward.
        ``training_step`` must own its own gradient-enabled forward, backward, and
        optimizer update. A bare ``optimizer.step`` does not satisfy this caller
        contract, although this generic transaction can check only callability. The
        receipt proves verification, not no-grad provenance or training success; a
        callback exception propagates after the transaction has consumed its comparison
        evidence.
        """

        if not callable(training_step):
            with self._lock:
                self._require_state_locked("compare and release", (TransactionState.SEALED, TransactionState.ACTIVE))
                self._reject_locked("full_distribution.transaction.training_step must be callable")
        try:
            with self._lock:
                self._require_state_locked("compare and release", (TransactionState.SEALED, TransactionState.ACTIVE))
                for chunk in trainer_chunks:
                    self._verify_trainer_chunk_locked(chunk)
                receipt = self._finish_locked()
        except BaseException as exc:
            with self._lock:
                if self._state not in (
                    TransactionState.FAILED,
                    TransactionState.RELEASED,
                    TransactionState.CONSUMED,
                ):
                    self._mark_failed_locked(f"full_distribution.transaction.compare_error={type(exc).__name__}: {exc}")
            raise
        return training_step(receipt)

    def _finish_locked(self) -> VerificationReceipt:
        manifest = self._require_manifest_locked()
        train = tuple(item.occurrence for item in manifest.dispositions if item.kind is Disposition.TRAIN)
        train_set = set(train)
        missing_engine = train_set.difference(self._received_occurrences)
        unexpected_engine = self._received_occurrences.difference(train_set)
        missing_trainer = train_set.difference(self._verified_occurrences)
        unexpected_trainer = self._verified_occurrences.difference(train_set)
        if missing_engine or unexpected_engine or missing_trainer or unexpected_trainer:
            self._reject_locked(
                "full_distribution.transaction.incomplete: "
                f"missing_engine={len(missing_engine)} unexpected_engine={len(unexpected_engine)} "
                f"missing_trainer={len(missing_trainer)} unexpected_trainer={len(unexpected_trainer)}"
            )
        if self._engine_rows or self._row_bytes:
            self._reject_locked("full_distribution.transaction.release retained verified rows")
        missing_ack = set(self._chunk_receipts).difference(self._acknowledgements)
        extra_ack = set(self._acknowledgements).difference(self._chunk_receipts)
        if missing_ack or extra_ack:
            self._reject_locked(
                f"full_distribution.transaction.release_ack missing={sorted(missing_ack)} "
                f"unexpected={sorted(extra_ack)}"
            )
        if self._worker_release_proof is None:
            self._reject_locked("full_distribution.transaction.worker_release proof is missing")

        by_kind = {
            kind: tuple(item.occurrence for item in manifest.dispositions if item.kind is kind) for kind in Disposition
        }
        engine_occurrences = tuple(item.occurrence for item in manifest.engine_manifest.occurrences)
        chunks = tuple(self._chunk_receipts[index] for index in sorted(self._chunk_receipts))
        acknowledgements = tuple(self._acknowledgements[index] for index in sorted(self._acknowledgements))
        ledger_token_ids = self._ledger_bytes // _FP32_BYTES
        captured_bytes = len(engine_occurrences) * manifest.engine_manifest.vocab_size * _FP32_BYTES
        verified_bytes = sum(item.row_bytes for item in chunks)

        self._state = TransactionState.FINALIZING
        cleanup_errors = self._run_cleanups_locked()
        if cleanup_errors:
            first = cleanup_errors[0]
            self._failure_reason = f"full_distribution.transaction.cleanup_error={type(first).__name__}: {first}"
            self._clear_evidence_locked()
            self._state = TransactionState.RELEASED
            raise FullDistributionRefusal(self._failure_reason) from first
        if self._state is not TransactionState.FINALIZING:
            if self._failure_reason is None:
                self._failure_reason = "full_distribution.transaction.cleanup changed transaction state"
            self._clear_evidence_locked()
            self._state = TransactionState.RELEASED
            raise FullDistributionRefusal(self._failure_reason)

        receipt = VerificationReceipt(
            key=self.key,
            weight=manifest.engine_manifest.weight,
            temperature_fp32_bits=manifest.engine_manifest.temperature_fp32_bits,
            vocab_size=manifest.engine_manifest.vocab_size,
            engine_occurrences=engine_occurrences,
            train_occurrences=train,
            masked_occurrences=by_kind[Disposition.MASKED],
            discarded_occurrences=by_kind[Disposition.DISCARDED],
            synthetic_occurrences=by_kind[Disposition.SYNTHETIC],
            ledger_token_ids=ledger_token_ids,
            captured_engine_bytes=captured_bytes,
            verified_engine_bytes=verified_bytes,
            chunks=chunks,
            release_acknowledgements=acknowledgements,
        )
        self._clear_evidence_locked()
        self._receipt = receipt
        self._state = TransactionState.CONSUMED
        return receipt

    def mark_failed(self, reason: str) -> None:
        """Latch an external producer/transport failure and release evidence."""

        if not isinstance(reason, str) or not reason:
            reason = "full_distribution.transaction.failure: unspecified failure"
        elif not reason.startswith("full_distribution."):
            reason = f"full_distribution.transaction.failure: {reason}"
        with self._lock:
            if self._state in (
                TransactionState.FAILED,
                TransactionState.RELEASED,
                TransactionState.CONSUMED,
            ):
                return
            self._mark_failed_locked(reason)

    def release(self) -> None:
        """Idempotently release evidence without authorizing the training callback."""

        with self._lock:
            if self._state in (TransactionState.RELEASED, TransactionState.CONSUMED):
                return
            self._clear_evidence_locked()
            errors = self._run_cleanups_locked()
            self._state = TransactionState.RELEASED
            if errors:
                first = errors[0]
                if self._failure_reason is None:
                    self._failure_reason = (
                        f"full_distribution.transaction.cleanup_error={type(first).__name__}: {first}"
                    )
                raise FullDistributionRefusal(self._failure_reason) from first

    def _require_manifest_locked(self) -> SealedManifest:
        if self._manifest is None:
            self._reject_locked("full_distribution.transaction requires sealed engine manifest")
        return self._manifest

    def _require_key_locked(self, key: TransactionKey) -> None:
        if key != self.key:
            self._reject_locked(f"full_distribution.transaction.key active={self.key!r} received={key!r}")

    def _check_chunk_identity_locked(
        self,
        key: TransactionKey,
        weight: WeightIdentity,
        temperature_fp32_bits: int,
        vocab_size: int,
        side: str,
    ) -> None:
        manifest = self._require_manifest_locked().engine_manifest
        self._require_key_locked(key)
        if weight != manifest.weight:
            self._reject_locked(f"full_distribution.transaction.{side}.weight mismatch")
        if temperature_fp32_bits != manifest.temperature_fp32_bits:
            self._reject_locked(f"full_distribution.transaction.{side}.temperature mismatch")
        if vocab_size != manifest.vocab_size:
            self._reject_locked(f"full_distribution.transaction.{side}.vocab_size mismatch")

    def _require_state_locked(self, operation: str, allowed: tuple[TransactionState, ...]) -> None:
        if self._state in allowed:
            return
        prior = f"; prior failure={self._failure_reason}" if self._failure_reason else ""
        reason = f"full_distribution.transaction.lifecycle cannot {operation} in state={self._state.value}{prior}"
        if self._state in (
            TransactionState.FAILED,
            TransactionState.RELEASED,
            TransactionState.CONSUMED,
        ):
            raise FullDistributionRefusal(reason)
        self._reject_locked(reason)

    def _reject_locked(self, reason: str, *, cause: Exception | None = None) -> Never:
        self._mark_failed_locked(reason)
        if cause is None:
            raise FullDistributionRefusal(reason)
        raise FullDistributionRefusal(reason) from cause

    def _mark_failed_locked(self, reason: str) -> None:
        if self._failure_reason is None:
            self._failure_reason = reason
        self._state = TransactionState.FAILED
        self._clear_evidence_locked()
        self._run_cleanups_locked()

    def _clear_evidence_locked(self) -> None:
        self._manifest = None
        self._engine_rows.clear()
        self._received_occurrences.clear()
        self._verified_occurrences.clear()
        self._chunk_receipts.clear()
        self._acknowledgements.clear()
        self._worker_release_proof = None
        self._verified_chunks.clear()
        self._ledger_bytes = 0
        self._row_bytes = 0

    def _run_cleanups_locked(self) -> list[Exception]:
        cleanups, self._cleanups = self._cleanups, []
        errors: list[Exception] = []
        for callback in reversed(cleanups):
            try:
                callback()
            except Exception as exc:  # noqa: BLE001 -- every owner still needs cleanup
                errors.append(exc)
        return errors


def compare_and_release[T](
    transaction: FullDistributionTransaction,
    trainer_chunks: Iterable[TrainerRowChunk],
    training_step: Callable[[VerificationReceipt], T],
) -> T:
    if not isinstance(transaction, FullDistributionTransaction):
        raise TypeError("full_distribution.transaction must be FullDistributionTransaction")
    return transaction.compare_and_release(trainer_chunks, training_step)


__all__ = [
    "ChunkReceipt",
    "Disposition",
    "EngineManifest",
    "EngineOccurrence",
    "EngineRowChunk",
    "FullDistributionTransaction",
    "ReleaseAcknowledgement",
    "RequestLedger",
    "RowDisposition",
    "RowOccurrence",
    "SealedManifest",
    "TrainerRowChunk",
    "TrainerManifest",
    "TransactionKey",
    "TransactionState",
    "VerificationReceipt",
    "WorkerReleaseProof",
    "compare_and_release",
]
