"""CPU tests for the manifest-first exact full-distribution transaction."""

from __future__ import annotations

import threading
from dataclasses import fields

import pytest
import torch

from isoexec.checks.full_distribution import FullDistributionRefusal, WeightIdentity
from isoexec.checks.full_distribution_transaction import (
    Disposition,
    EngineManifest,
    EngineOccurrence,
    EngineRowChunk,
    FullDistributionTransaction,
    ReleaseAcknowledgement,
    RequestLedger,
    RowDisposition,
    RowOccurrence,
    SealedManifest,
    TrainerManifest,
    TrainerRowChunk,
    TransactionKey,
    TransactionState,
    WorkerReleaseProof,
)

_KEY = TransactionKey("transaction-7", "worker-incarnation-a", 7)
_WEIGHT = WeightIdentity("harness", "weights-7")
_TEMP_BITS = 0x3F800000
_VOCAB = 5


def _row(offset: float = 0.0) -> torch.Tensor:
    return torch.tensor([-0.25, -1.5, -2.75, -3.0, -4.5], dtype=torch.float32) + offset


def _bits(row: torch.Tensor, token: int) -> int:
    return int(row.view(torch.int32)[token].item()) & 0xFFFFFFFF


def _flip(row: torch.Tensor, token: int) -> torch.Tensor:
    changed = row.clone()
    changed.view(torch.int32)[token] ^= 1
    return changed


def _transaction(
    key: TransactionKey = _KEY,
    *,
    expected_rows: int = 8,
    expected_vocab: int = _VOCAB,
    expected_token_ids: int = 32,
    max_rows: int = 8,
    max_vocab: int = _VOCAB,
    max_token_ids: int = 32,
    max_bytes: int = 4096,
) -> FullDistributionTransaction:
    return FullDistributionTransaction(
        key,
        expected_rows=expected_rows,
        expected_vocab=expected_vocab,
        expected_token_ids=expected_token_ids,
        max_rows=max_rows,
        max_vocab=max_vocab,
        max_token_ids=max_token_ids,
        max_bytes=max_bytes,
    )


def _manifest(
    occurrences: tuple[RowOccurrence, ...],
    rows: tuple[torch.Tensor, ...],
    tokens: tuple[int, ...],
    ledgers: tuple[RequestLedger, ...],
    dispositions: tuple[RowDisposition, ...] | None = None,
    *,
    key: TransactionKey = _KEY,
    weight: WeightIdentity = _WEIGHT,
    temperature_bits: int = _TEMP_BITS,
    vocab: int = _VOCAB,
) -> SealedManifest:
    semantics = tuple(
        EngineOccurrence(occurrence, token, _bits(row, token))
        for occurrence, row, token in zip(occurrences, rows, tokens, strict=True)
    )
    engine = EngineManifest(key, weight, ledgers, semantics, temperature_bits, vocab)
    if dispositions is None:
        dispositions = tuple(
            RowDisposition(occurrence, Disposition.TRAIN, _bits(row, token))
            for occurrence, row, token in zip(occurrences, rows, tokens, strict=True)
        )
    return SealedManifest(engine, dispositions)


def _engine_chunk(
    occurrences: tuple[RowOccurrence, ...],
    rows: torch.Tensor,
    *,
    key: TransactionKey = _KEY,
    chunk_index: int = 0,
    weight: WeightIdentity = _WEIGHT,
    temperature_bits: int = _TEMP_BITS,
) -> EngineRowChunk:
    return EngineRowChunk(key, chunk_index, weight, temperature_bits, occurrences, rows)


def _trainer_manifest(manifest: SealedManifest) -> TrainerManifest:
    train_request_ids = {item.occurrence.request_id for item in manifest.dispositions if item.kind is Disposition.TRAIN}
    return TrainerManifest(
        manifest.key,
        tuple(ledger for ledger in manifest.engine_manifest.ledgers if ledger.request_id in train_request_ids),
    )


def _trainer_chunk(
    occurrences: tuple[RowOccurrence, ...],
    rows: torch.Tensor,
    tokens: tuple[int, ...],
    *,
    key: TransactionKey = _KEY,
    chunk_index: int = 0,
    weight: WeightIdentity = _WEIGHT,
    temperature_bits: int = _TEMP_BITS,
    sampled_bits: tuple[int, ...] | None = None,
) -> TrainerRowChunk:
    if sampled_bits is None:
        sampled_bits = tuple(_bits(row, token) for row, token in zip(rows, tokens, strict=True))
    return TrainerRowChunk(
        key,
        chunk_index,
        weight,
        temperature_bits,
        occurrences,
        rows,
        tokens,
        sampled_bits,
    )


def _ack_and_confirm(
    transaction: FullDistributionTransaction,
    manifest: SealedManifest,
    *receipts,
) -> None:
    acknowledgements = tuple(ReleaseAcknowledgement.from_receipt(receipt) for receipt in receipts)
    for acknowledgement in acknowledgements:
        transaction.acknowledge_release(acknowledgement)
    transaction.confirm_worker_release(WorkerReleaseProof(manifest.key, manifest, acknowledgements))


def _single(
    *, key: TransactionKey = _KEY, acknowledge: bool = True
) -> tuple[FullDistributionTransaction, RowOccurrence, torch.Tensor, TrainerRowChunk]:
    occurrence = RowOccurrence("request", 2)
    row = _row()
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 2)),)
    manifest = _manifest(
        (occurrence,),
        (row,),
        (2,),
        (RequestLedger("request", (7, 8, 2)),),
        dispositions,
        key=key,
    )
    transaction = _transaction(key)
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    receipt = transaction.accept_engine_chunk(_engine_chunk((occurrence,), row.unsqueeze(0), key=key))
    if acknowledge:
        _ack_and_confirm(transaction, manifest, receipt)
    trainer = _trainer_chunk((occurrence,), row.unsqueeze(0), (2,), key=key)
    return transaction, occurrence, row, trainer


def test_success_accounts_all_dispositions_reorders_rows_and_calls_after_cleanup():
    train_a = RowOccurrence("request-a", 2)
    train_b = RowOccurrence("request-a", 3)
    masked = RowOccurrence("request-b", 1)
    discarded = RowOccurrence("request-c", 1)
    synthetic = RowOccurrence("request-d", 0)
    rows = (_row(), _row(-10), _row(-20), _row(-30))
    tokens = (2, 3, 4, 1)
    ledgers = (
        RequestLedger("request-a", (10, 11, 2, 3)),
        RequestLedger("request-b", (20, 4)),
        RequestLedger("request-c", (30, 1)),
    )
    dispositions = (
        RowDisposition(train_a, Disposition.TRAIN, _bits(rows[0], 2)),
        RowDisposition(train_b, Disposition.TRAIN, _bits(rows[1], 3)),
        RowDisposition(masked, Disposition.MASKED),
        RowDisposition(discarded, Disposition.DISCARDED),
        RowDisposition(synthetic, Disposition.SYNTHETIC),
    )
    manifest = _manifest((train_a, train_b, masked, discarded), rows, tokens, ledgers, dispositions)
    transaction = _transaction()
    events: list[str] = []
    transaction.register_cleanup(lambda: events.append("cleanup"))
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    assert transaction.retained_bytes == sum(len(item.token_ids) for item in ledgers) * 4
    engine = torch.stack(rows[:2])
    receipt = transaction.accept_engine_chunk(_engine_chunk((train_a, train_b), engine))
    _ack_and_confirm(transaction, manifest, receipt)
    trainer = _trainer_chunk((train_b, train_a), torch.stack((rows[1], rows[0])), (3, 2))

    def on_verified(final):
        assert transaction.state is TransactionState.CONSUMED
        assert transaction.retained_bytes == 0
        assert transaction.receipt is final
        assert events == ["cleanup"]
        return final

    final = transaction.compare_and_release((trainer,), on_verified)
    assert final.verified_rows == 2
    assert final.masked_occurrences == (masked,)
    assert final.discarded_occurrences == (discarded,)
    assert final.synthetic_occurrences == (synthetic,)
    assert final.chunks == (receipt,)


def test_ledgers_are_stored_once_and_chunks_have_no_history_payload():
    assert "histories" not in {item.name for item in fields(EngineRowChunk)}
    assert "histories" not in {item.name for item in fields(TrainerRowChunk)}
    transaction, _, _, trainer = _single()
    assert transaction.retained_bytes == 3 * 4 + _VOCAB * 4
    transaction.verify_trainer_chunk(trainer)
    assert transaction.retained_row_bytes == 0
    assert transaction.retained_bytes == 3 * 4


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"expected_rows": 2, "max_rows": 1}, "expected_rows"),
        ({"expected_vocab": 6, "max_vocab": 5}, "expected_vocab"),
        ({"expected_token_ids": 4, "max_token_ids": 3}, "expected_token_ids"),
        (
            {
                "expected_rows": 1,
                "expected_vocab": 5,
                "expected_token_ids": 3,
                "max_rows": 1,
                "max_vocab": 5,
                "max_token_ids": 3,
                "max_bytes": 31,
            },
            "expected_bytes",
        ),
    ],
)
def test_constructor_preflight_rejects_bounds_outside_caps(kwargs, match):
    with pytest.raises(FullDistributionRefusal, match=match):
        _transaction(**kwargs)


@pytest.mark.parametrize("case", ["rows", "vocab", "token_ids"])
def test_seal_rejects_underreported_actual_manifest(case: str):
    first = RowOccurrence("request", 1)
    row = _row()
    dispositions = (RowDisposition(first, Disposition.TRAIN, _bits(row, 1)),)
    ledger = RequestLedger("request", (9, 1))
    manifest = _manifest((first,), (row,), (1,), (ledger,), dispositions)
    kwargs = {"expected_rows": 1, "expected_vocab": _VOCAB, "expected_token_ids": 2}
    if case == "rows":
        synthetic = RowOccurrence("synthetic", 0)
        dispositions = dispositions + (RowDisposition(synthetic, Disposition.SYNTHETIC),)
        manifest = SealedManifest(manifest.engine_manifest, dispositions)
    elif case == "vocab":
        kwargs["expected_vocab"] = _VOCAB - 1
    else:
        kwargs["expected_token_ids"] = 1
    transaction = _transaction(**kwargs)
    with pytest.raises(FullDistributionRefusal, match=f"{case}.*underreported"):
        transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    assert transaction.state is TransactionState.FAILED


def test_manifest_requires_complete_coverage_only_allows_extra_synthetic_and_nonempty_train():
    occurrence = RowOccurrence("request", 1)
    row = _row()
    engine = EngineManifest(
        _KEY,
        _WEIGHT,
        (RequestLedger("request", (9, 1)),),
        (EngineOccurrence(occurrence, 1, _bits(row, 1)),),
        _TEMP_BITS,
        _VOCAB,
    )
    with pytest.raises(ValueError, match="missing dispositions"):
        SealedManifest(engine, (RowDisposition(RowOccurrence("synthetic", 0), Disposition.SYNTHETIC),))
    with pytest.raises(ValueError, match="only SYNTHETIC"):
        SealedManifest(
            engine,
            (
                RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 1)),
                RowDisposition(RowOccurrence("extra", 0), Disposition.MASKED),
            ),
        )
    with pytest.raises(ValueError, match="SYNTHETIC may not"):
        SealedManifest(engine, (RowDisposition(occurrence, Disposition.SYNTHETIC),))
    with pytest.raises(ValueError, match="at least one TRAIN"):
        SealedManifest(engine, (RowDisposition(occurrence, Disposition.MASKED),))


def test_manifest_checks_ledger_action_and_rollout_sample_link():
    occurrence = RowOccurrence("request", 1)
    row = _row()
    with pytest.raises(ValueError, match="action disagrees"):
        EngineManifest(
            _KEY,
            _WEIGHT,
            (RequestLedger("request", (9, 2)),),
            (EngineOccurrence(occurrence, 1, _bits(row, 1)),),
            _TEMP_BITS,
            _VOCAB,
        )
    engine = EngineManifest(
        _KEY,
        _WEIGHT,
        (RequestLedger("request", (9, 1)),),
        (EngineOccurrence(occurrence, 1, _bits(row, 1)),),
        _TEMP_BITS,
        _VOCAB,
    )
    with pytest.raises(ValueError, match="rollout_sampled_link"):
        SealedManifest(
            engine,
            (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 1) ^ 1),),
        )


def test_engine_manifest_requires_exact_request_set_and_contiguous_position_suffix():
    row = _row()
    occurrence = RowOccurrence("request", 1)
    with pytest.raises(ValueError, match="ledger request ids must exactly match"):
        EngineManifest(
            _KEY,
            _WEIGHT,
            (RequestLedger("request", (9, 1)), RequestLedger("unused", (7,))),
            (EngineOccurrence(occurrence, 1, _bits(row, 1)),),
            _TEMP_BITS,
            _VOCAB,
        )

    later = RowOccurrence("request", 3)
    with pytest.raises(ValueError, match="contiguous suffix"):
        EngineManifest(
            _KEY,
            _WEIGHT,
            (RequestLedger("request", (9, 1, 2, 3)),),
            (
                EngineOccurrence(occurrence, 1, _bits(row, 1)),
                EngineOccurrence(later, 3, _bits(row, 3)),
            ),
            _TEMP_BITS,
            _VOCAB,
        )


def test_caller_dispositions_must_equal_engine_sealed_manifest():
    occurrence = RowOccurrence("request", 1)
    row = _row()
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 1)),)
    manifest = _manifest((occurrence,), (row,), (1,), (RequestLedger("request", (9, 1)),), dispositions)
    transaction = _transaction()
    changed = (RowDisposition(occurrence, Disposition.MASKED),)
    with pytest.raises(FullDistributionRefusal, match="disagree"):
        transaction.seal(manifest, changed, _trainer_manifest(manifest))
    assert transaction.state is TransactionState.FAILED


def test_trainer_manifest_must_bind_the_exact_engine_history_once():
    occurrence = RowOccurrence("request", 2)
    row = _row()
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 2)),)
    manifest = _manifest(
        (occurrence,),
        (row,),
        (2,),
        (RequestLedger("request", (7, 8, 2)),),
        dispositions,
    )
    wrong_history = TrainerManifest(_KEY, (RequestLedger("request", (7, 9, 2)),))
    transaction = _transaction()
    with pytest.raises(FullDistributionRefusal, match="trainer_ledger token ids disagree"):
        transaction.seal(manifest, dispositions, wrong_history)
    assert transaction.state is TransactionState.FAILED


def test_equal_histories_from_distinct_requests_keep_distinct_occurrences():
    left = RowOccurrence("left", 2)
    right = RowOccurrence("right", 2)
    row = _row()
    ledgers = (RequestLedger("left", (7, 8, 1)), RequestLedger("right", (7, 8, 1)))
    dispositions = (
        RowDisposition(left, Disposition.TRAIN, _bits(row, 1)),
        RowDisposition(right, Disposition.TRAIN, _bits(row, 1)),
    )
    manifest = _manifest((left, right), (row, row), (1, 1), ledgers, dispositions)
    transaction = _transaction()
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    receipt = transaction.accept_engine_chunk(_engine_chunk((left, right), torch.stack((row, row))))
    _ack_and_confirm(transaction, manifest, receipt)
    final = transaction.compare_and_release(
        (_trainer_chunk((right, left), torch.stack((row, row)), (1, 1)),),
        lambda value: value,
    )
    assert final.train_occurrences == (left, right)


def test_engine_chunk_before_manifest_fails_closed():
    occurrence = RowOccurrence("request", 1)
    transaction = _transaction()
    with pytest.raises(FullDistributionRefusal, match="state=new"):
        transaction.accept_engine_chunk(_engine_chunk((occurrence,), _row().unsqueeze(0)))
    assert transaction.state is TransactionState.FAILED


@pytest.mark.parametrize("case", ["weight", "temperature", "vocab"])
def test_engine_chunk_identity_mismatch_fails_closed(case: str):
    occurrence = RowOccurrence("request", 1)
    row = _row()
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 1)),)
    manifest = _manifest((occurrence,), (row,), (1,), (RequestLedger("request", (9, 1)),), dispositions)
    transaction = _transaction()
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    weight = WeightIdentity("harness", "other") if case == "weight" else _WEIGHT
    temperature = 0x3F000000 if case == "temperature" else _TEMP_BITS
    rows = (
        torch.cat((row, torch.tensor([-9.0], dtype=torch.float32))).unsqueeze(0)
        if case == "vocab"
        else row.unsqueeze(0)
    )
    with pytest.raises(FullDistributionRefusal, match=case):
        transaction.accept_engine_chunk(_engine_chunk((occurrence,), rows, weight=weight, temperature_bits=temperature))
    assert transaction.state is TransactionState.FAILED


def test_missing_or_nontrain_engine_rows_fail_closed():
    train = RowOccurrence("request", 1)
    masked = RowOccurrence("request", 2)
    rows = (_row(), _row(-10))
    dispositions = (
        RowDisposition(train, Disposition.TRAIN, _bits(rows[0], 1)),
        RowDisposition(masked, Disposition.MASKED),
    )
    manifest = _manifest(
        (train, masked),
        rows,
        (1, 2),
        (RequestLedger("request", (9, 1, 2)),),
        dispositions,
    )
    transaction = _transaction()
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    with pytest.raises(FullDistributionRefusal, match="engine_chunk_coverage"):
        transaction.accept_engine_chunk(_engine_chunk((train, masked), torch.stack(rows)))

    transaction = _transaction()
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    with pytest.raises(FullDistributionRefusal, match="incomplete"):
        transaction.compare_and_release((), lambda _: pytest.fail("must not authorize"))


def test_engine_sampled_scalar_must_link_to_exact_row():
    occurrence = RowOccurrence("request", 1)
    row = _row()
    engine = EngineManifest(
        _KEY,
        _WEIGHT,
        (RequestLedger("request", (9, 1)),),
        (EngineOccurrence(occurrence, 1, _bits(row, 1) ^ 1),),
        _TEMP_BITS,
        _VOCAB,
    )
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 1) ^ 1),)
    transaction = _transaction()
    sealed = SealedManifest(engine, dispositions)
    transaction.seal(sealed, dispositions, _trainer_manifest(sealed))
    with pytest.raises(FullDistributionRefusal, match="engine_sampled_link"):
        transaction.accept_engine_chunk(_engine_chunk((occurrence,), row.unsqueeze(0)))


def test_trainer_before_matching_engine_chunk_fails_closed():
    transaction, _, _, trainer = _single()
    transaction.release()
    occurrence = RowOccurrence("request", 2)
    row = _row()
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 2)),)
    manifest = _manifest((occurrence,), (row,), (2,), (RequestLedger("request", (7, 8, 2)),), dispositions)
    transaction = _transaction()
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    with pytest.raises(FullDistributionRefusal, match="trainer_before_engine"):
        transaction.verify_trainer_chunk(trainer)
    assert transaction.state is TransactionState.FAILED


def test_unsampled_full_row_bit_flip_blocks_authorization():
    transaction, occurrence, row, _ = _single()
    changed = _flip(row, 4)
    trainer = _trainer_chunk((occurrence,), changed.unsqueeze(0), (2,))
    with pytest.raises(FullDistributionRefusal, match="transaction.bits"):
        transaction.compare_and_release((trainer,), lambda _: pytest.fail("must not authorize"))


def test_signed_zero_is_compared_by_bit_pattern():
    occurrence = RowOccurrence("request", 1)
    engine_row = torch.tensor([0.0, -1.0, -2.0, -3.0, -4.0], dtype=torch.float32)
    trainer_row = engine_row.clone()
    trainer_row[0] = -0.0
    dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(engine_row, 1)),)
    manifest = _manifest(
        (occurrence,),
        (engine_row,),
        (1,),
        (RequestLedger("request", (9, 1)),),
        dispositions,
    )
    transaction = _transaction()
    transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
    receipt = transaction.accept_engine_chunk(_engine_chunk((occurrence,), engine_row.unsqueeze(0)))
    _ack_and_confirm(transaction, manifest, receipt)
    with pytest.raises(FullDistributionRefusal, match="transaction.bits"):
        transaction.compare_and_release(
            (_trainer_chunk((occurrence,), trainer_row.unsqueeze(0), (1,)),),
            lambda _: pytest.fail("must not authorize"),
        )


def test_trainer_sampled_scalar_must_link_to_loss_row():
    transaction, occurrence, row, _ = _single()
    trainer = _trainer_chunk((occurrence,), row.unsqueeze(0), (2,), sampled_bits=(_bits(row, 2) ^ 1,))
    with pytest.raises(FullDistributionRefusal, match="trainer_sampled_link"):
        transaction.compare_and_release((trainer,), lambda _: pytest.fail("must not authorize"))


@pytest.mark.parametrize("component", ["engine", "trainer", "ack"])
@pytest.mark.parametrize("stale_field", ["generation", "incarnation"])
def test_stale_generation_or_process_incarnation_is_rejected(component: str, stale_field: str):
    stale = TransactionKey(
        _KEY.id,
        "worker-incarnation-b" if stale_field == "incarnation" else _KEY.process_incarnation,
        _KEY.generation + (1 if stale_field == "generation" else 0),
    )
    if component == "engine":
        transaction, occurrence, row, _ = _single()
        transaction.release()
        dispositions = (RowDisposition(occurrence, Disposition.TRAIN, _bits(row, 2)),)
        manifest = _manifest((occurrence,), (row,), (2,), (RequestLedger("request", (7, 8, 2)),), dispositions)
        transaction = _transaction()
        transaction.seal(manifest, dispositions, _trainer_manifest(manifest))
        with pytest.raises(FullDistributionRefusal, match="transaction.key"):
            transaction.accept_engine_chunk(_engine_chunk((occurrence,), row.unsqueeze(0), key=stale))
    elif component == "trainer":
        transaction, occurrence, row, _ = _single()
        with pytest.raises(FullDistributionRefusal, match="transaction.key"):
            transaction.verify_trainer_chunk(_trainer_chunk((occurrence,), row.unsqueeze(0), (2,), key=stale))
    else:
        transaction, occurrence, row, _ = _single(acknowledge=False)
        receipt = next(iter(transaction._chunk_receipts.values()))
        stale_ack = ReleaseAcknowledgement(stale, receipt.chunk_index, receipt.occurrences, receipt.row_bytes)
        with pytest.raises(FullDistributionRefusal, match="transaction.key"):
            transaction.acknowledge_release(stale_ack)


def test_missing_or_wrong_release_acknowledgement_blocks_callback():
    transaction, _, _, trainer = _single(acknowledge=False)
    transaction.verify_trainer_chunk(trainer)
    with pytest.raises(FullDistributionRefusal, match="release_ack"):
        transaction.compare_and_release((), lambda _: pytest.fail("must not authorize"))

    transaction, occurrence, row, _ = _single(acknowledge=False)
    receipt = next(iter(transaction._chunk_receipts.values()))
    wrong = ReleaseAcknowledgement(receipt.key, receipt.chunk_index, (RowOccurrence("other", 0),), receipt.row_bytes)
    with pytest.raises(FullDistributionRefusal, match="release_ack mismatch"):
        transaction.acknowledge_release(wrong)


def test_chunk_ack_without_final_worker_release_proof_blocks_callback():
    transaction, _, _, trainer = _single(acknowledge=False)
    receipt = next(iter(transaction._chunk_receipts.values()))
    transaction.acknowledge_release(ReleaseAcknowledgement.from_receipt(receipt))
    transaction.verify_trainer_chunk(trainer)
    with pytest.raises(FullDistributionRefusal, match="worker_release proof is missing"):
        transaction.compare_and_release((), lambda _: pytest.fail("must not authorize"))


def test_duplicate_engine_or_trainer_chunk_is_terminal():
    transaction, occurrence, row, trainer = _single(acknowledge=False)
    with pytest.raises(FullDistributionRefusal, match="engine_duplicate_chunk"):
        transaction.accept_engine_chunk(_engine_chunk((occurrence,), row.unsqueeze(0)))
    assert transaction.state is TransactionState.FAILED

    transaction, _, _, trainer = _single()
    transaction.verify_trainer_chunk(trainer)
    with pytest.raises(FullDistributionRefusal, match="trainer_duplicate_chunk"):
        transaction.verify_trainer_chunk(trainer)
    assert transaction.state is TransactionState.FAILED


def test_cleanup_failure_does_not_publish_receipt_or_call_callback():
    transaction, _, _, trainer = _single()
    calls: list[str] = []

    def cleanup() -> None:
        calls.append("cleanup")
        raise RuntimeError("cannot disarm")

    transaction.register_cleanup(cleanup)
    with pytest.raises(FullDistributionRefusal, match="cleanup_error"):
        transaction.compare_and_release((trainer,), lambda _: calls.append("authorized"))
    assert calls == ["cleanup"]
    assert transaction.receipt is None
    assert transaction.state is TransactionState.RELEASED
    assert transaction.retained_bytes == 0


def test_cleanup_cannot_mark_failed_and_still_authorize():
    transaction, _, _, trainer = _single()
    calls: list[str] = []

    def cleanup() -> None:
        calls.append("cleanup")
        transaction.mark_failed("cleanup rejected external release")

    transaction.register_cleanup(cleanup)
    with pytest.raises(FullDistributionRefusal, match="cleanup rejected"):
        transaction.compare_and_release((trainer,), lambda _: calls.append("authorized"))
    assert calls == ["cleanup"]
    assert transaction.receipt is None
    assert transaction.state is TransactionState.RELEASED


def test_iterator_full_distribution_refusal_is_terminal_and_cleans_up():
    transaction, _, _, trainer = _single()
    calls: list[str] = []
    transaction.register_cleanup(lambda: calls.append("cleanup"))

    def broken_chunks():
        yield trainer
        raise FullDistributionRefusal("transport stopped")

    with pytest.raises(FullDistributionRefusal, match="transport stopped"):
        transaction.compare_and_release(broken_chunks(), lambda _: calls.append("authorized"))
    assert calls == ["cleanup"]
    assert transaction.state is TransactionState.FAILED
    assert transaction.receipt is None
    with pytest.raises(FullDistributionRefusal, match="state=failed"):
        transaction.compare_and_release((), lambda _: calls.append("authorized"))


def test_callback_exception_propagates_unchanged_and_transaction_cannot_retry():
    transaction, _, _, trainer = _single()
    calls = 0

    def callback(_receipt):
        nonlocal calls
        calls += 1
        raise RuntimeError("optimizer failed")

    with pytest.raises(RuntimeError, match="optimizer failed"):
        transaction.compare_and_release((trainer,), callback)
    assert calls == 1
    assert transaction.state is TransactionState.CONSUMED
    assert transaction.receipt is not None
    with pytest.raises(FullDistributionRefusal, match="state=consumed"):
        transaction.compare_and_release((), callback)
    assert calls == 1


def test_rlock_serializes_duplicate_concurrent_trainer_submissions():
    transaction, _, _, trainer = _single()
    start = threading.Barrier(3)
    outcomes: list[str] = []

    def submit() -> None:
        start.wait()
        try:
            transaction.verify_trainer_chunk(trainer)
            outcomes.append("ok")
        except FullDistributionRefusal:
            outcomes.append("refused")

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["ok", "refused"]
    assert transaction.state is TransactionState.FAILED
    assert transaction.receipt is None


@pytest.mark.parametrize(
    "rows, match",
    [
        (torch.ones(1, _VOCAB, dtype=torch.float64), "dtype"),
        (torch.tensor([[-1.0, -2.0, float("nan"), -4.0, -5.0]]), "finite"),
        (torch.ones(1, _VOCAB * 2, dtype=torch.float32)[:, ::2], "contiguous"),
    ],
)
def test_transport_chunks_require_lossless_cpu_fp32_rows(rows: torch.Tensor, match: str):
    with pytest.raises(FullDistributionRefusal, match=match):
        _engine_chunk((RowOccurrence("request", 1),), rows)
