"""L0 (CPU) -- exact full raw-logprob evidence and harness-scoped C gate."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from isoexec.checks import full_distribution
from isoexec.checks.full_distribution import (
    FullDistributionMismatch,
    FullDistributionRefusal,
    FullDistributionSession,
    FullDistributionState,
    RowContext,
    RowIdentity,
    WeightIdentity,
    capture_producer_rows,
    compare_full_distribution,
    fp32_scalar_bits,
    run_full_distribution_gate,
    verify_then_step,
)

_TEMP_BITS = 0x3F800000


def _identity(
    history: tuple[int, ...] = (11, 12),
    *,
    weight: WeightIdentity | None = None,
    temperature_bits: int = _TEMP_BITS,
    vocab: int = 5,
) -> RowIdentity:
    return RowIdentity(
        weight=weight or WeightIdentity("harness", "weights-7"),
        history=history,
        temperature_fp32_bits=temperature_bits,
        vocab_size=vocab,
    )


def _row(vocab: int = 5) -> torch.Tensor:
    return torch.linspace(-0.25, -4.25, vocab, dtype=torch.float32)


def _session(
    expected: tuple[RowIdentity, ...],
    *,
    max_rows: int | None = None,
    max_vocab: int = 32,
    max_bytes: int = 4096,
) -> FullDistributionSession:
    return FullDistributionSession(
        expected,
        max_rows=max_rows or len(expected),
        max_vocab=max_vocab,
        max_bytes=max_bytes,
    )


def _flip_mantissa(row: torch.Tensor, index: int) -> torch.Tensor:
    changed = row.clone()
    bits = changed.view(torch.int32)
    bits[index] = int(bits[index].item()) ^ 1
    return changed


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().view(torch.int32).clone()


def _capture_pair(
    session: FullDistributionSession,
    identity: RowIdentity,
    trainer: torch.Tensor,
    engine: torch.Tensor,
) -> None:
    session.capture("engine", identity, engine)
    session.capture("trainer", identity, trainer)


def test_comparator_accepts_independent_equal_bit_patterns():
    trainer = _row()
    engine = trainer.clone()
    assert trainer.untyped_storage().data_ptr() != engine.untyped_storage().data_ptr()
    assert compare_full_distribution(trainer, engine) is None


def test_session_verdict_cannot_be_replaced_by_a_caller_comparator():
    identity = _identity(vocab=4)
    with pytest.raises(TypeError, match="unexpected keyword argument 'comparator'"):
        FullDistributionSession(
            (identity,),
            max_rows=1,
            max_vocab=4,
            max_bytes=32,
            comparator=lambda *_: None,  # type: ignore[call-arg]
        )


def test_signed_zero_values_are_equal_but_their_bits_are_not():
    trainer = torch.tensor([0.0], dtype=torch.float32)
    engine = torch.tensor([-0.0], dtype=torch.float32)
    assert torch.equal(trainer, engine)

    mismatch = compare_full_distribution(trainer, engine)
    assert mismatch == FullDistributionMismatch(
        first_token=0,
        trainer_value=0.0,
        engine_value=-0.0,
        trainer_u32=0x00000000,
        engine_u32=0x80000000,
        mismatch_count=1,
        diagnostic_ulp_distance=1,
    )


@pytest.mark.parametrize("index", [0, 3, 6], ids=["first", "middle", "last"])
def test_one_mantissa_bit_at_first_middle_or_last_token_is_a_mismatch(index: int):
    trainer = torch.tensor([1.5, -2.5, 3.5, -4.5, 5.5, -6.5, 7.5], dtype=torch.float32)
    engine = _flip_mantissa(trainer, index)

    mismatch = compare_full_distribution(trainer, engine)
    assert mismatch is not None
    assert mismatch.first_token == index
    assert mismatch.mismatch_count == 1
    assert mismatch.trainer_u32 ^ mismatch.engine_u32 == 1
    assert mismatch.diagnostic_ulp_distance == 1


def test_diagnostics_report_the_first_token_and_total_mismatch_count():
    trainer = _row(7)
    engine = trainer.clone()
    for index in (1, 3, 6):
        engine = _flip_mantissa(engine, index)

    mismatch = compare_full_distribution(trainer, engine)
    assert mismatch is not None
    assert mismatch.first_token == 1
    assert mismatch.mismatch_count == 3
    assert mismatch.trainer_value == trainer[1].item()
    assert mismatch.engine_value == engine[1].item()


@pytest.mark.parametrize("delta", [-1, 1])
def test_comparator_refuses_vocabulary_size_off_by_one(delta: int):
    with pytest.raises(FullDistributionRefusal, match="full_distribution.shape"):
        compare_full_distribution(_row(5), _row(5 + delta))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_comparator_refuses_every_non_fp32_dtype(dtype: torch.dtype):
    with pytest.raises(FullDistributionRefusal, match=r"\.dtype="):
        compare_full_distribution(torch.ones(4, dtype=dtype), torch.ones(4, dtype=torch.float32))


@pytest.mark.parametrize(
    "bad",
    [
        torch.empty(0, dtype=torch.float32),
        torch.ones(1, 4, dtype=torch.float32),
        torch.arange(8, dtype=torch.float32)[::2],
    ],
    ids=["empty", "rank-two", "noncontiguous"],
)
def test_comparator_refuses_non_rows(bad: torch.Tensor):
    with pytest.raises(FullDistributionRefusal, match="full_distribution.trainer"):
        compare_full_distribution(bad, torch.ones(max(bad.numel(), 1), dtype=torch.float32))


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_comparator_refuses_nonfinite_rows(bad_value: float):
    trainer = torch.tensor([-1.0, bad_value], dtype=torch.float32)
    with pytest.raises(FullDistributionRefusal, match="finite=False"):
        compare_full_distribution(trainer, torch.tensor([-1.0, -2.0], dtype=torch.float32))


def test_raw_logprob_bits_detect_a_difference_hidden_by_probability_underflow():
    trainer = torch.tensor([-1000.0, -1100.0], dtype=torch.float32)
    engine = _flip_mantissa(trainer, 1)
    assert torch.equal(trainer.exp(), engine.exp())  # both probability rows underflow to zero
    assert compare_full_distribution(trainer, engine) is not None


def test_fp32_scalar_bits_reads_the_exact_producer_tensor_without_a_cast():
    temperatures = torch.tensor([0.5, 1.0], dtype=torch.float32)
    assert fp32_scalar_bits(temperatures[1]) == _TEMP_BITS
    with pytest.raises(FullDistributionRefusal, match="temperature.dtype"):
        fp32_scalar_bits(torch.tensor(1.0, dtype=torch.float64))
    with pytest.raises(FullDistributionRefusal, match="temperature.shape"):
        fp32_scalar_bits(torch.ones(2, dtype=torch.float32))
    with pytest.raises(FullDistributionRefusal, match="finite positive"):
        fp32_scalar_bits(torch.tensor(float("inf"), dtype=torch.float32))


def test_producer_capture_derives_temperature_and_vocab_instead_of_trusting_context():
    weight = WeightIdentity("harness", "weights-7")
    context = RowContext(weight, (11, 12))
    temperature = torch.tensor(0.7, dtype=torch.float32)
    actual = RowIdentity(weight, context.history, fp32_scalar_bits(temperature), 7)
    session = _session((actual,), max_vocab=8)
    rows = torch.randn(1, 7, generator=torch.Generator().manual_seed(81))

    assert capture_producer_rows(session, "engine", (context,), rows, temperature) == (actual,)

    wrong_temperature = torch.nextafter(temperature, torch.tensor(float("inf"), dtype=torch.float32))
    with pytest.raises(FullDistributionRefusal, match="unexpected row"):
        capture_producer_rows(session, "trainer", (context,), rows.clone(), wrong_temperature)
    assert session.state is FullDistributionState.FAILED


def test_producer_capture_none_temperature_means_exact_fp32_one():
    weight = WeightIdentity("harness", "weights-7")
    context = RowContext(weight, (21,))
    identity = RowIdentity(weight, context.history, _TEMP_BITS, 4)
    session = _session((identity,))

    assert capture_producer_rows(session, "engine", (context,), _row(4).unsqueeze(0), None) == (identity,)


def test_weight_and_row_identities_are_immutable_and_every_field_matters():
    base = _identity()
    variants = (
        replace(base, weight=WeightIdentity("source_sha256", "0" * 64)),
        replace(base, weight=WeightIdentity("harness", "weights-8")),
        replace(base, history=(11, 13)),
        replace(base, temperature_fp32_bits=base.temperature_fp32_bits + 1),
        replace(base, vocab_size=base.vocab_size + 1),
    )
    assert len({base, *variants}) == 1 + len(variants)
    with pytest.raises(FrozenInstanceError):
        base.vocab_size = 6  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        base.weight.value = "changed"  # type: ignore[misc]


def test_invalid_identity_fields_fail_closed():
    with pytest.raises(ValueError, match="weight.kind"):
        WeightIdentity("unknown", "w")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="64-hex source_sha256"):
        WeightIdentity("source_sha256", "not-a-digest")
    assert WeightIdentity("source_sha256", "a" * 64) != WeightIdentity("applied_sha256", "a" * 64)
    with pytest.raises(TypeError, match="exact tuple"):
        RowIdentity(WeightIdentity("harness", "w"), [1], _TEMP_BITS, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite positive"):
        RowIdentity(WeightIdentity("harness", "w"), (1,), 0, 4)
    with pytest.raises(ValueError, match="vocab_size"):
        RowIdentity(WeightIdentity("harness", "w"), (1,), _TEMP_BITS, 0)


@pytest.mark.parametrize("field", ["weight", "temperature", "vocab_size"])
def test_one_pre_step_session_requires_one_model_scoring_domain(field: str):
    first = _identity((1,), vocab=4)
    if field == "weight":
        second = replace(first, history=(2,), weight=WeightIdentity("harness", "weights-after"))
    elif field == "temperature":
        second = replace(first, history=(2,), temperature_fp32_bits=_TEMP_BITS + 1)
    else:
        second = replace(first, history=(2,), vocab_size=5)

    with pytest.raises(FullDistributionRefusal, match=rf"expected\.{field}"):
        _session((first, second), max_rows=2)


def test_reordered_captures_align_by_row_identity_not_position():
    first = _identity((1,), vocab=4)
    second = _identity((2,), vocab=4)
    first_row = _row(4)
    second_row = _row(4) - 10.0
    session = _session((first, second))
    # Keep all four producer allocations alive. The gate intentionally records
    # addresses without retaining source tensors, so allocator reuse after a free
    # is allowed to cause a fail-closed (but flaky here) alias refusal.
    engine_second = second_row.clone()
    engine_first = first_row.clone()
    trainer_first = first_row.clone()
    trainer_second = second_row.clone()

    session.capture("engine", second, engine_second)
    session.capture("engine", first, engine_first)
    session.capture("trainer", first, trainer_first)
    session.capture("trainer", second, trainer_second)
    assert session.state is FullDistributionState.COMPLETE
    session.verify()
    assert session.state is FullDistributionState.VERIFIED
    assert session.verified_rows == 2
    session.release()


def test_duplicate_expected_capture_and_unexpected_identity_each_fail():
    identity = _identity(vocab=4)
    with pytest.raises(FullDistributionRefusal, match="duplicate row identities"):
        _session((identity, identity))

    duplicate = _session((identity,))
    duplicate.capture("trainer", identity, _row(4))
    with pytest.raises(FullDistributionRefusal, match="trainer.duplicate"):
        duplicate.capture("trainer", identity, _row(4))
    assert duplicate.state is FullDistributionState.FAILED
    assert duplicate.retained_bytes == 0

    unexpected = _session((identity,))
    with pytest.raises(FullDistributionRefusal, match="unexpected row"):
        unexpected.capture("engine", _identity((99,), vocab=4), _row(4))
    assert unexpected.state is FullDistributionState.FAILED


def test_capture_after_complete_terminal_fails_and_cannot_be_recovered_into_a_step():
    identity = _identity(vocab=4)
    session = _session((identity,))
    trainer = _row(4)
    engine = trainer.clone()
    _capture_pair(session, identity, trainer, engine)
    assert session.state is FullDistributionState.COMPLETE

    with pytest.raises(FullDistributionRefusal, match="cannot capture in state=complete"):
        session.capture("engine", identity, engine.clone())
    assert session.state is FullDistributionState.FAILED

    calls = 0

    def step():
        nonlocal calls
        calls += 1

    with pytest.raises(FullDistributionRefusal, match="prior failure=.*state=complete"):
        verify_then_step(session, step)
    assert calls == 0
    assert session.state is FullDistributionState.RELEASED


@pytest.mark.parametrize("delta", [-1, 1])
def test_session_refuses_vocabulary_size_off_by_one_before_comparison(delta: int):
    identity = _identity(vocab=5)
    session = _session((identity,))
    with pytest.raises(FullDistributionRefusal, match="vocab_size"):
        session.capture("trainer", identity, _row(5 + delta))
    assert session.state is FullDistributionState.FAILED
    assert session.retained_bytes == 0


def test_capture_owns_a_copy_that_survives_source_mutation():
    identity = _identity(vocab=4)
    original = _row(4)
    trainer_source = original.clone()
    engine_source = original.clone()
    session = _session((identity,))
    session.capture("trainer", identity, trainer_source)
    trainer_source.add_(1000.0)
    session.capture("engine", identity, engine_source)
    session.verify()
    assert session.state is FullDistributionState.VERIFIED
    session.release()


def test_cross_side_views_of_one_storage_are_rejected_as_an_alias():
    identity = _identity(vocab=4)
    backing = _row(8)
    trainer = backing[:4]
    engine = backing[4:]
    assert trainer.is_contiguous() and engine.is_contiguous()
    assert trainer.untyped_storage().data_ptr() == engine.untyped_storage().data_ptr()
    session = _session((identity,))
    session.capture("engine", identity, engine)
    with pytest.raises(FullDistributionRefusal, match="full_distribution.alias"):
        session.capture("trainer", identity, trainer)
    assert session.state is FullDistributionState.FAILED
    assert session.retained_bytes == 0


def test_row_and_byte_caps_fail_before_retaining_an_over_cap_artifact():
    first = _identity((1,), vocab=4)
    second = _identity((2,), vocab=4)
    with pytest.raises(FullDistributionRefusal, match="max_rows"):
        _session((first, second), max_rows=1)

    vocab_limited = _session((first,), max_vocab=3)
    with pytest.raises(FullDistributionRefusal, match="max_vocab"):
        vocab_limited.capture("trainer", first, _row(4))
    assert vocab_limited.retained_bytes == 0

    byte_limited = _session((first,), max_bytes=31)
    byte_limited.capture("trainer", first, _row(4))
    assert byte_limited.retained_bytes == 16
    with pytest.raises(FullDistributionRefusal, match="max_bytes"):
        byte_limited.capture("engine", first, _row(4).clone())
    assert byte_limited.retained_bytes == 0


def test_zero_and_partial_sessions_fail_instead_of_looking_verified():
    identity = _identity(vocab=4)
    with pytest.raises(FullDistributionRefusal, match="at least one"):
        _session(())

    empty = _session((identity,))
    with pytest.raises(FullDistributionRefusal, match="missing"):
        empty.verify()
    assert empty.state is FullDistributionState.FAILED

    partial = _session((identity,))
    partial.capture("trainer", identity, _row(4))
    with pytest.raises(FullDistributionRefusal, match="missing"):
        partial.verify()
    assert partial.state is FullDistributionState.FAILED
    assert partial.retained_bytes == 0


def test_a_session_cannot_be_reused_after_success_failure_or_release():
    identity = _identity(vocab=4)

    success = _session((identity,))
    _capture_pair(success, identity, _row(4), _row(4).clone())
    success.verify()
    with pytest.raises(FullDistributionRefusal, match="state=verified"):
        success.verify()
    success.release()

    failed = _session((identity,))
    _capture_pair(failed, identity, _row(4), _flip_mantissa(_row(4), 2))
    with pytest.raises(FullDistributionRefusal, match="full_distribution.bits"):
        failed.verify()
    with pytest.raises(FullDistributionRefusal, match="state=failed"):
        failed.capture("trainer", identity, _row(4))
    failed.release()

    released = _session((identity,))
    released.release()
    released.release()  # cleanup itself is intentionally idempotent
    with pytest.raises(FullDistributionRefusal, match="state=released"):
        released.verify()
    with pytest.raises(FullDistributionRefusal, match="state=released"):
        released.capture("trainer", identity, _row(4))
    assert released.state is FullDistributionState.RELEASED


def test_successful_step_and_coordinator_reuse_never_step_twice():
    identity = _identity(vocab=4)
    row = _row(4)
    direct = _session((identity,))
    _capture_pair(direct, identity, row, row.clone())
    direct_calls = 0

    def direct_step():
        nonlocal direct_calls
        direct_calls += 1

    verify_then_step(direct, direct_step)
    with pytest.raises(FullDistributionRefusal, match="state=released"):
        verify_then_step(direct, direct_step)
    assert direct_calls == 1

    coordinated = _session((identity,))
    coordinator_calls = 0
    collection_calls = 0

    def collect():
        nonlocal collection_calls
        collection_calls += 1
        _capture_pair(coordinated, identity, row.clone(), row.clone())

    def coordinated_step():
        nonlocal coordinator_calls
        coordinator_calls += 1

    run_full_distribution_gate(coordinated, collect, coordinated_step)
    with pytest.raises(FullDistributionRefusal, match="requires state=empty, got released"):
        run_full_distribution_gate(coordinated, collect, coordinated_step)
    assert collection_calls == 1
    assert coordinator_calls == 1


def test_release_clears_tensors_and_runs_registered_cleanups_once_in_lifo_order():
    identity = _identity(vocab=4)
    events: list[str] = []
    session = _session((identity,))
    session.register_cleanup(lambda: events.append("first"))
    session.register_cleanup(lambda: events.append("second"))
    session.capture("trainer", identity, _row(4))
    assert session.retained_bytes == 16
    session.release()
    session.release()
    assert session.state is FullDistributionState.RELEASED
    assert session.retained_bytes == 0
    assert session.captured_rows == 0
    assert events == ["second", "first"]


def test_mark_failed_is_nonraising_but_terminal_and_gate_will_not_step():
    identity = _identity(vocab=4)
    session = _session((identity,))
    cleanups: list[str] = []
    session.register_cleanup(lambda: cleanups.append("disarmed"))
    session.mark_failed("engine_fallback")
    calls = 0

    def step():
        nonlocal calls
        calls += 1

    with pytest.raises(FullDistributionRefusal, match="prior failure=.*engine_fallback"):
        verify_then_step(session, step)
    assert calls == 0
    assert session.state is FullDistributionState.RELEASED
    assert session.retained_bytes == 0
    assert cleanups == ["disarmed"]


def test_repeated_terminal_marks_never_raise_or_replace_the_first_reason():
    identity = _identity(vocab=4)
    session = _session((identity,))
    session.mark_failed("engine_fallback")
    first_reason = session.failure_reason
    session.mark_failed("observer_also_failed")
    assert session.state is FullDistributionState.FAILED
    assert session.failure_reason == first_reason

    session.release()
    session.mark_failed("late_cleanup_failure")
    assert session.state is FullDistributionState.RELEASED
    assert session.failure_reason == first_reason


def test_noncallable_cleanup_terminal_fails_and_prior_cleanup_still_releases():
    identity = _identity(vocab=4)
    session = _session((identity,))
    events: list[str] = []
    session.register_cleanup(lambda: events.append("disarmed"))
    with pytest.raises(FullDistributionRefusal, match="cleanup"):
        session.register_cleanup(None)  # type: ignore[arg-type]
    assert session.state is FullDistributionState.FAILED
    session.release()
    assert session.state is FullDistributionState.RELEASED
    assert events == ["disarmed"]


@pytest.mark.parametrize("terminal", ["failed", "released"])
def test_late_cleanup_registration_is_refused_and_never_stored(terminal: str):
    identity = _identity(vocab=4)
    session = _session((identity,))
    if terminal == "failed":
        session.mark_failed("injected failure")
    else:
        session.release()
    calls: list[str] = []

    with pytest.raises(FullDistributionRefusal, match=rf"state={terminal}"):
        session.register_cleanup(lambda: calls.append("late"))
    session.release()
    assert calls == []


def test_real_sgd_with_momentum_runs_once_only_after_complete_exact_verification(monkeypatch):
    identity = _identity(vocab=4)

    direct_parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    direct_optimizer = torch.optim.SGD([direct_parameter], lr=0.25, momentum=0.9)
    direct_parameter.grad = torch.tensor([2.0], dtype=torch.float32)
    direct_before = _bits(direct_parameter)
    direct_optimizer.step()
    assert not torch.equal(_bits(direct_parameter), direct_before)
    assert "momentum_buffer" in direct_optimizer.state[direct_parameter]

    events: list[str] = []

    def observed_compare(trainer: torch.Tensor, engine: torch.Tensor):
        events.append("verify")
        return compare_full_distribution(trainer, engine)

    monkeypatch.setattr(full_distribution, "compare_full_distribution", observed_compare)
    session = _session((identity,))
    session.capture("engine", identity, _row(4).clone())
    events.append("engine_capture")
    session.capture("trainer", identity, _row(4).clone())
    events.append("trainer_capture")

    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    optimizer = torch.optim.SGD([parameter], lr=0.25, momentum=0.9)
    parameter.grad = torch.tensor([2.0], dtype=torch.float32)
    before = _bits(parameter)
    calls = 0

    def step():
        nonlocal calls
        assert session.state is FullDistributionState.RELEASED
        assert session.verified_rows == 1
        events.append("step")
        calls += 1
        return optimizer.step()

    verify_then_step(session, step)
    assert events == ["engine_capture", "trainer_capture", "verify", "step"]
    assert calls == 1
    assert not torch.equal(_bits(parameter), before)
    assert "momentum_buffer" in optimizer.state[parameter]
    assert session.state is FullDistributionState.RELEASED
    assert session.retained_bytes == 0


@pytest.mark.parametrize("failure", ["mismatch", "missing", "capture", "comparator"])
def test_pre_step_failures_leave_parameter_bits_and_optimizer_state_unchanged(failure: str, monkeypatch):
    identity = _identity(vocab=5)

    def comparator(trainer: torch.Tensor, engine: torch.Tensor):
        if failure == "comparator":
            raise ArithmeticError("injected comparator failure")
        return compare_full_distribution(trainer, engine)

    if failure == "comparator":
        monkeypatch.setattr(full_distribution, "compare_full_distribution", comparator)
    session = _session((identity,))
    trainer = _row(5)
    engine = trainer.clone()
    if failure == "mismatch":
        engine = _flip_mantissa(engine, 4)

    if failure == "capture":
        with pytest.raises(FullDistributionRefusal, match="vocab_size"):
            session.capture("engine", identity, _row(4))
    else:
        session.capture("engine", identity, engine)
        if failure != "missing":
            session.capture("trainer", identity, trainer)

    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    optimizer = torch.optim.SGD([parameter], lr=0.25, momentum=0.9)
    parameter.grad = torch.tensor([2.0], dtype=torch.float32)
    before = _bits(parameter)
    calls = 0

    def step():
        nonlocal calls
        calls += 1
        optimizer.step()

    expected_error = ArithmeticError if failure == "comparator" else FullDistributionRefusal
    with pytest.raises(expected_error):
        verify_then_step(session, step)
    assert calls == 0
    assert torch.equal(_bits(parameter), before)
    assert not optimizer.state
    assert session.state is FullDistributionState.RELEASED
    assert session.retained_bytes == 0


def test_duplicate_capture_cannot_be_recovered_into_a_step():
    identity = _identity(vocab=4)
    session = _session((identity,))
    session.capture("engine", identity, _row(4))
    with pytest.raises(FullDistributionRefusal, match="engine.duplicate"):
        session.capture("engine", identity, _row(4).clone())
    calls = 0

    def step():
        nonlocal calls
        calls += 1

    with pytest.raises(FullDistributionRefusal):
        verify_then_step(session, step)
    assert calls == 0
    assert session.state is FullDistributionState.RELEASED


def test_optimizer_callback_exception_propagates_and_releases_the_session():
    identity = _identity(vocab=4)
    session = _session((identity,))
    _capture_pair(session, identity, _row(4), _row(4).clone())

    def step():
        raise LookupError("injected step failure")

    with pytest.raises(LookupError, match="injected step failure"):
        verify_then_step(session, step)
    assert session.state is FullDistributionState.RELEASED
    assert session.retained_bytes == 0
    assert session.failure_reason is None


def test_cleanup_failure_refuses_before_optimizer_mutation():
    identity = _identity(vocab=4)
    session = _session((identity,))
    trainer = _row(4)
    _capture_pair(session, identity, trainer, trainer.clone())
    session.register_cleanup(lambda: (_ for _ in ()).throw(LookupError("disarm failed")))

    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    optimizer = torch.optim.SGD([parameter], lr=0.25, momentum=0.9)
    parameter.grad = torch.tensor([2.0], dtype=torch.float32)
    before = _bits(parameter)
    calls = 0

    def step():
        nonlocal calls
        calls += 1
        optimizer.step()

    with pytest.raises(FullDistributionRefusal, match="cleanup_error=LookupError"):
        verify_then_step(session, step)
    assert calls == 0
    assert torch.equal(_bits(parameter), before)
    assert not optimizer.state
    assert session.state is FullDistributionState.RELEASED


def test_cleanup_terminal_mark_without_an_exception_still_blocks_the_step():
    identity = _identity(vocab=4)
    session = _session((identity,))
    trainer = _row(4)
    _capture_pair(session, identity, trainer, trainer.clone())
    session.register_cleanup(lambda: session.mark_failed("cleanup_detected_terminal_failure"))
    calls = 0

    def step():
        nonlocal calls
        calls += 1

    with pytest.raises(FullDistributionRefusal, match="cleanup_detected_terminal_failure"):
        verify_then_step(session, step)
    assert calls == 0
    assert session.state is FullDistributionState.RELEASED


def test_full_lifecycle_coordinator_releases_a_pre_capture_exception():
    identity = _identity(vocab=4)
    session = _session((identity,))
    events: list[str] = []

    def collect():
        session.register_cleanup(lambda: events.append("disarmed"))
        raise LookupError("producer failed before capture")

    with pytest.raises(LookupError, match="producer failed before capture"):
        run_full_distribution_gate(session, collect, lambda: pytest.fail("step must not run"))
    assert events == ["disarmed"]
    assert session.state is FullDistributionState.RELEASED
    assert "collect_evidence_error=LookupError" in (session.failure_reason or "")


def test_full_lifecycle_coordinator_rejects_prepopulated_state_and_disarms():
    identity = _identity(vocab=4)
    session = _session((identity,))
    events: list[str] = []
    session.register_cleanup(lambda: events.append("disarmed"))
    session.capture("trainer", identity, _row(4))
    calls = 0

    def step():
        nonlocal calls
        calls += 1

    with pytest.raises(FullDistributionRefusal, match="requires state=empty, got capturing"):
        run_full_distribution_gate(session, lambda: None, step)
    assert calls == 0
    assert events == ["disarmed"]
    assert session.state is FullDistributionState.RELEASED


def test_sampled_only_scalar_can_match_while_the_full_gate_refuses_an_unsampled_bit():
    identity = _identity(vocab=5)
    sampled_token = 1
    trainer = _row(5)
    engine = _flip_mantissa(trainer, 4)
    assert trainer[sampled_token].view(torch.int32).item() == engine[sampled_token].view(torch.int32).item()

    session = _session((identity,))
    _capture_pair(session, identity, trainer, engine)
    calls = 0

    def step():
        nonlocal calls
        calls += 1

    with pytest.raises(FullDistributionRefusal, match="full_distribution.bits"):
        verify_then_step(session, step)
    assert calls == 0
    assert session.mismatch is not None
    assert session.mismatch[1].first_token == 4
