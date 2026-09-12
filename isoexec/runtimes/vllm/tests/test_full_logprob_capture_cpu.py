"""CPU contract tests for the exact V1 sampler full-row observation seam."""

from __future__ import annotations

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.checks.full_distribution import (
    FullDistributionRefusal,
    FullDistributionSession,
    RowContext,
    RowIdentity,
    WeightIdentity,
    capture_producer_rows,
    run_full_distribution_gate,
)
from isoexec.runtimes.vllm import full_distribution_capture as capture
from isoexec.runtimes.vllm import vllm_patches as patches


@pytest.fixture(autouse=True)
def reset_capture(monkeypatch):
    capture._reset_for_tests()
    monkeypatch.setattr(
        patches,
        "_CL_STATE",
        {"calls": 0, "rowinv_owned": 0, "incumbent": 0, "reported": 0},
    )


def _wrapper(*, got, temperature=None, probe_fallback=False, incumbent=None):
    state = {"full_rows": 0, "original_calls": 0, "rowinv_calls": 0, "temperature": None}

    def original(logits):
        state["original_calls"] += 1
        return got if incumbent is None else incumbent

    def prepare_logits(logits):
        return logits

    def rowinv(logits, *, src_dtype, reference, temperature):
        state["rowinv_calls"] += 1
        state["temperature"] = temperature
        assert src_dtype is logits.dtype
        if probe_fallback:
            return reference()
        if got is None:
            return None
        state["full_rows"] += logits.shape[0]
        return got

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        original,
        rowinv,
        lambda: state["full_rows"],
        prepare_logits,
        lambda: temperature,
    )
    return wrapped, state


def test_owned_rowinv_return_is_observed_in_place_once_with_actual_temperature_and_shape():
    logits = torch.randn(2, 3, dtype=torch.bfloat16)
    # Deliberately a different V from the input fixture: the observer must derive
    # vocabulary size from the actual producer output, not from armed metadata.
    got = torch.randn(2, 7, dtype=torch.float32)
    bits_before = got.view(torch.int32).clone()
    temperature = torch.tensor(0.7, dtype=torch.float32)
    wrapped, state = _wrapper(got=got, temperature=temperature)
    contexts = [object(), object()]
    observed = []
    releases = []

    patches.arm_vllm_full_logprob_capture(
        contexts,
        lambda rows, temp, ctx: observed.append((rows, temp, ctx)),
        lambda reason: pytest.fail(f"unexpected terminal failure: {reason}"),
        register_release=releases.append,
    )
    contexts.append(object())
    out = wrapped(logits)

    assert out is got
    assert torch.equal(out.view(torch.int32), bits_before)
    assert observed == [(got, temperature, tuple(contexts[:2]))]
    assert observed[0][0].shape == (2, 7)
    assert state["temperature"] is temperature
    assert capture.active_transaction_id() is None

    # The lifecycle owner may call its registered cleanup after the one-shot was
    # consumed; a stale release is idempotent and cannot affect another arm.
    assert len(releases) == 1
    releases[0]()
    wrapped(logits)
    assert len(observed) == 1


def test_none_temperature_is_forwarded_as_the_fp32_one_spelling():
    got = torch.zeros(1, 5, dtype=torch.float32)
    wrapped, state = _wrapper(got=got, temperature=None)
    observed = []
    patches.arm_vllm_full_logprob_capture(
        ["weight/history"],
        lambda rows, temp, contexts: observed.append((rows, temp, contexts)),
        lambda reason: pytest.fail(f"unexpected terminal failure: {reason}"),
    )

    assert wrapped(torch.zeros(1, 2, dtype=torch.float32)) is got
    assert state["temperature"] is None
    assert observed == [(got, None, ("weight/history",))]


@pytest.mark.parametrize("unsampled_bit_flip", [False, True], ids=["exact", "unsampled-mismatch"])
def test_fake_sampler_to_exact_session_to_sgd_vertical_slice(unsampled_bit_flip: bool):
    weight = WeightIdentity("harness", "tiny-checkpoint")
    context = RowContext(weight, (5, 8, 13))
    identity = RowIdentity(weight, context.history, 0x3F800000, 5)
    session = FullDistributionSession((identity,), max_rows=1, max_vocab=5, max_bytes=40)
    engine = torch.tensor([[-0.2, -1.3, -2.4, -3.5, -4.6]], dtype=torch.float32)
    wrapped, _state = _wrapper(got=engine, temperature=None)

    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    optimizer = torch.optim.SGD([parameter], lr=0.25, momentum=0.9)
    parameter.grad = torch.tensor([2.0], dtype=torch.float32)
    before = parameter.detach().view(torch.int32).clone()
    calls = 0

    def step():
        nonlocal calls
        calls += 1
        optimizer.step()

    def collect():
        patches.arm_vllm_full_logprob_capture(
            (context,),
            lambda rows, temperature, contexts: capture_producer_rows(session, "engine", contexts, rows, temperature),
            session.mark_failed,
            register_release=session.register_cleanup,
        )
        assert wrapped(torch.zeros(1, 3, dtype=torch.float32)) is engine
        trainer = engine.clone()
        if unsampled_bit_flip:
            sampled_token = 1
            trainer.view(torch.int32)[0, 4] ^= 1
            assert trainer[0, sampled_token].view(torch.int32) == engine[0, sampled_token].view(torch.int32)
        capture_producer_rows(
            session,
            "trainer",
            (context,),
            trainer,
            torch.tensor(1.0, dtype=torch.float32),
        )

    if unsampled_bit_flip:
        with pytest.raises(FullDistributionRefusal, match="full_distribution.bits"):
            run_full_distribution_gate(session, collect, step)
        assert calls == 0
        assert torch.equal(parameter.detach().view(torch.int32), before)
        assert not optimizer.state
    else:
        run_full_distribution_gate(session, collect, step)
        assert calls == 1
        assert not torch.equal(parameter.detach().view(torch.int32), before)


def test_disabled_capture_does_not_read_the_rowinv_census():
    got = torch.zeros(1, 5, dtype=torch.float32)

    def rowinv(logits, **kwargs):
        return got

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        lambda logits: pytest.fail("rowinv-owned output must be returned directly"),
        rowinv,
        lambda: pytest.fail("disabled capture must not read the full-row census"),
        lambda logits: logits,
        lambda: None,
    )

    assert wrapped(torch.zeros(1, 2, dtype=torch.float32)) is got


@pytest.mark.parametrize("probe_fallback", [False, True])
def test_armed_non_rowinv_outcome_marks_engine_fallback_and_returns_incumbent_unchanged(probe_fallback):
    incumbent = torch.tensor([[1.0, -2.0]], dtype=torch.float32)
    bits_before = incumbent.view(torch.int32).clone()
    wrapped, state = _wrapper(
        got=incumbent if probe_fallback else None,
        probe_fallback=probe_fallback,
        incumbent=incumbent,
    )
    failures = []
    observed = []
    patches.arm_vllm_full_logprob_capture(
        [object()],
        lambda *args: observed.append(args),
        failures.append,
    )

    out = wrapped(torch.zeros(1, 2, dtype=torch.float32))

    assert out is incumbent
    assert torch.equal(out.view(torch.int32), bits_before)
    assert failures == [patches.ENGINE_FALLBACK]
    assert observed == []
    assert state["original_calls"] == 1
    assert capture.active_transaction_id() is None
    assert patches.sampler_logprobs_census()["incumbent"] == 1


def test_engine_fallback_terminally_blocks_the_integrated_optimizer_gate():
    weight = WeightIdentity("harness", "tiny-checkpoint")
    context = RowContext(weight, (3, 1, 4))
    identity = RowIdentity(weight, context.history, 0x3F800000, 5)
    session = FullDistributionSession((identity,), max_rows=1, max_vocab=5, max_bytes=40)
    incumbent = torch.zeros(1, 5, dtype=torch.float32)
    wrapped, _state = _wrapper(got=None, temperature=None, incumbent=incumbent)
    calls = 0

    def step():
        nonlocal calls
        calls += 1

    def collect():
        patches.arm_vllm_full_logprob_capture(
            (context,),
            lambda rows, temperature, contexts: capture_producer_rows(session, "engine", contexts, rows, temperature),
            session.mark_failed,
            register_release=session.register_cleanup,
        )
        assert wrapped(torch.zeros(1, 3, dtype=torch.float32)) is incumbent
        assert "engine_fallback" in (session.failure_reason or "")

    with pytest.raises(FullDistributionRefusal, match="prior failure=.*engine_fallback"):
        run_full_distribution_gate(session, collect, step)
    assert calls == 0


def test_pre_sampler_capture_failure_immediately_disarms_the_registered_tap():
    from isoexec.runtimes.eager import host as eager_host

    weight = WeightIdentity("harness", "tiny-checkpoint")
    context = RowContext(weight, (2, 7, 1, 8))
    identity = RowIdentity(weight, context.history, 0x3F800000, 5)
    session = FullDistributionSession((identity,), max_rows=1, max_vocab=5, max_bytes=40)

    def collect():
        patches.arm_vllm_full_logprob_capture(
            (context,),
            lambda rows, temperature, contexts: capture_producer_rows(session, "engine", contexts, rows, temperature),
            session.mark_failed,
            register_release=session.register_cleanup,
        )
        assert capture.active_transaction_id() is not None
        eager_host.compute_full_logprobs_for_check(torch.zeros(1, 5, dtype=torch.float32), 0.0)

    with pytest.raises(ValueError, match="temperature must be finite and positive"):
        run_full_distribution_gate(session, collect, lambda: pytest.fail("step must not run"))

    assert session.state.value == "released"
    assert capture.active_transaction_id() is None


@pytest.mark.parametrize(
    "temperature",
    [torch.tensor(0.7, dtype=torch.float64), torch.tensor([0.7, 0.8], dtype=torch.float32)],
)
def test_armed_invalid_temperature_marks_failure_refuses_and_disarms(temperature):
    got = torch.zeros(1, 2, dtype=torch.float32)
    wrapped, state = _wrapper(got=got, temperature=temperature)
    failures = []
    patches.arm_vllm_full_logprob_capture([object()], lambda *args: None, failures.append)

    with pytest.raises(Refusal, match="temperature buffer must contain one fp32 scalar"):
        wrapped(torch.zeros(1, 2, dtype=torch.float32))

    assert failures == [patches.ENGINE_TEMPERATURE_DTYPE]
    assert state["rowinv_calls"] == 0
    assert capture.active_transaction_id() is None


def test_observer_error_propagates_and_still_consumes_the_arm():
    got = torch.zeros(1, 2, dtype=torch.float32)
    wrapped, _state = _wrapper(got=got)
    failures = []

    def fail_observer(*args):
        raise LookupError("observer failed")

    patches.arm_vllm_full_logprob_capture([object()], fail_observer, failures.append)
    with pytest.raises(LookupError, match="observer failed"):
        wrapped(torch.zeros(1, 2, dtype=torch.float32))
    assert len(failures) == 1 and "observer failed" in failures[0]
    assert capture.active_transaction_id() is None


def test_partial_full_row_counter_delta_is_not_accepted_as_rowinv_owned():
    got = torch.zeros(2, 4, dtype=torch.float32)
    state = {"full_rows": 0}

    def rowinv(logits, **kwargs):
        state["full_rows"] += 1
        return got

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        lambda logits: pytest.fail("the non-None returned object must not be recomputed"),
        rowinv,
        lambda: state["full_rows"],
        lambda logits: logits,
        lambda: None,
    )
    failures = []
    patches.arm_vllm_full_logprob_capture([object(), object()], lambda *args: pytest.fail(), failures.append)

    assert wrapped(torch.zeros(2, 3, dtype=torch.float32)) is got
    assert failures == [patches.ENGINE_FALLBACK]
    assert capture.active_transaction_id() is None


def test_rowinv_error_propagates_and_still_consumes_the_arm():
    def rowinv(logits, **kwargs):
        raise LookupError("rowinv failed")

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        lambda logits: logits,
        rowinv,
        lambda: 0,
        lambda logits: logits,
        lambda: None,
    )
    failures = []
    patches.arm_vllm_full_logprob_capture([object()], lambda *args: None, failures.append)

    with pytest.raises(LookupError, match="rowinv failed"):
        wrapped(torch.zeros(1, 2, dtype=torch.float32))
    assert failures == [patches.ENGINE_CAPTURE_ERROR]
    assert capture.active_transaction_id() is None


def test_incumbent_error_propagates_marks_failure_and_consumes_the_arm():
    def original(logits):
        raise LookupError("incumbent failed")

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        original,
        lambda logits, **kwargs: None,
        lambda: 0,
        lambda logits: logits,
        lambda: None,
    )
    failures = []
    patches.arm_vllm_full_logprob_capture([object()], lambda *args: None, failures.append)

    with pytest.raises(LookupError, match="incumbent failed"):
        wrapped(torch.zeros(1, 2, dtype=torch.float32))
    assert failures == [patches.ENGINE_CAPTURE_ERROR]
    assert capture.active_transaction_id() is None


def test_owned_output_row_count_must_match_armed_context_count():
    got = torch.zeros(2, 4, dtype=torch.float32)
    wrapped, _state = _wrapper(got=got)
    failures = []
    observed = []
    patches.arm_vllm_full_logprob_capture([object()], lambda *args: observed.append(args), failures.append)

    with pytest.raises(capture.VllmCaptureError, match="contexts=1 rows=2"):
        wrapped(torch.zeros(2, 3, dtype=torch.float32))

    assert len(failures) == 1 and "row-context count mismatch" in failures[0]
    assert observed == []
    assert capture.active_transaction_id() is None


def test_release_registration_failure_clears_arm_and_double_arm_is_refused():
    with pytest.raises(ValueError, match="at least one row context"):
        patches.arm_vllm_full_logprob_capture([], lambda *args: None, lambda reason: None)

    first_release = patches.arm_vllm_full_logprob_capture([object()], lambda *args: None, lambda reason: None)
    with pytest.raises(RuntimeError, match="already armed"):
        patches.arm_vllm_full_logprob_capture([object()], lambda *args: None, lambda reason: None)
    first_release()

    second_release = patches.arm_vllm_full_logprob_capture([object()], lambda *args: None, lambda reason: None)
    first_release()  # a stale cleanup cannot release the new arm
    assert capture.active_transaction_id() is not None
    second_release()

    def reject_registration(callback):
        raise LookupError("registration failed")

    with pytest.raises(LookupError, match="registration failed"):
        patches.arm_vllm_full_logprob_capture(
            [object()],
            lambda *args: None,
            lambda reason: None,
            register_release=reject_registration,
        )
    assert capture.active_transaction_id() is None


def test_injected_installer_preserves_staticmethod_and_is_idempotent():
    class Sampler:
        @staticmethod
        def compute_logprobs(logits):
            return logits

    def rowinv(logits, **kwargs):
        return logits

    kwargs = (Sampler, rowinv, lambda: 0, lambda logits: logits, lambda: None)
    assert patches._install_vllm_sampler_compute_logprobs(*kwargs)
    descriptor = Sampler.__dict__["compute_logprobs"]
    assert isinstance(descriptor, staticmethod)
    installed = descriptor.__func__
    assert getattr(installed, "_isoexec_rowinv_full_row_hook", False)
    assert patches._install_vllm_sampler_compute_logprobs(*kwargs)
    assert Sampler.__dict__["compute_logprobs"].__func__ is installed
