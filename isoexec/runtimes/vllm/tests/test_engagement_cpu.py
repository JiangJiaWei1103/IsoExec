"""The live sampling boundary excludes warmups and latches only a successful check."""

from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.vllm import engagement


def test_empty_state_skips_and_first_live_sample_checks_once(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    calls = []
    monkeypatch.setattr(engagement, "check_engagement", lambda *a, **kw: calls.append("check"))

    @engagement.after_sampling
    def sample(runner):
        calls.append("sample")
        runner.execute_model_state = None
        return "output"

    runner = SimpleNamespace(execute_model_state=None, get_model=lambda: model)
    assert sample(runner) == "output"
    assert calls == ["sample"] and not model._engagement_checked
    runner.execute_model_state = object()
    assert sample(runner) == "output"
    assert calls == ["sample", "sample", "check"] and model._engagement_checked
    runner.execute_model_state = object()
    sample(runner)
    assert calls.count("check") == 1


def test_failed_check_does_not_latch(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())

    def refuse(*args, **kwargs):
        raise Refusal("engagement: expected negative")

    monkeypatch.setattr(engagement, "check_engagement", refuse)
    sample = engagement.after_sampling(lambda runner: "output")
    with pytest.raises(Refusal, match="engagement"):
        sample(SimpleNamespace(execute_model_state=object(), get_model=lambda: model))
    assert not model._engagement_checked


class _StageOutput:
    """Stands in for ``vllm.sequence.IntermediateTensors``."""


def test_a_non_last_pipeline_stage_is_checked_when_it_hands_its_stream_on(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    calls = []
    monkeypatch.setattr(engagement, "check_engagement", lambda *a, **kw: calls.append(kw["side"]))
    outputs = iter([None, "EMPTY_MODEL_RUNNER_OUTPUT", _StageOutput(), _StageOutput()])
    forward = engagement.after_stage_forward(lambda runner, scheduler_output: next(outputs), _StageOutput)
    runner = SimpleNamespace(get_model=lambda: model)
    # the last stage returns None (sampling follows) and an idle step returns the empty output: no check
    assert forward(runner, object()) is None and forward(runner, object()) == "EMPTY_MODEL_RUNNER_OUTPUT"
    assert calls == [] and not model._engagement_checked
    assert isinstance(forward(runner, object()), _StageOutput)
    assert calls == ["engine"] and model._engagement_checked
    forward(runner, object())
    assert calls == ["engine"], "checked once, like the sampling boundary"


def test_a_stage_forward_without_a_model_refuses(monkeypatch):
    forward = engagement.after_stage_forward(lambda runner: _StageOutput(), _StageOutput)
    with pytest.raises(Refusal, match="pipeline stage forward has no attached IsoExec model"):
        forward(SimpleNamespace(get_model=lambda: None))


def test_execution_readiness_is_checked_before_every_native_replay():
    calls = []
    ready = False

    def require_ready():
        calls.append("gate")
        if not ready:
            raise Refusal("weight_sync: native execution is blocked")

    model = SimpleNamespace(require_execution_ready=require_ready, _engagement_checked=True)
    runner = SimpleNamespace(get_model=lambda: model)
    forward = engagement.after_stage_forward(lambda _: calls.append("native replay"), _StageOutput)
    with pytest.raises(Refusal, match="native execution is blocked"):
        forward(runner)
    assert calls == ["gate"]
    ready = True
    forward(runner)
    forward(runner)
    assert calls == ["gate", "gate", "native replay", "gate", "native replay"]
    ready = False
    with pytest.raises(Refusal, match="native execution is blocked"):
        forward(runner)
    assert calls[-1] == "gate"
