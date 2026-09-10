"""The live sampling boundary excludes warmups and latches only a successful check."""

from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.vllm import engagement


def test_empty_state_skips_and_first_live_sample_checks_once(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, table=object())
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
    model = SimpleNamespace(_engagement_checked=False, table=object())

    def refuse(*args, **kwargs):
        raise Refusal("engagement: expected negative")

    monkeypatch.setattr(engagement, "check_engagement", refuse)
    sample = engagement.after_sampling(lambda runner: "output")
    with pytest.raises(Refusal, match="engagement"):
        sample(SimpleNamespace(execute_model_state=object(), get_model=lambda: model))
    assert not model._engagement_checked
