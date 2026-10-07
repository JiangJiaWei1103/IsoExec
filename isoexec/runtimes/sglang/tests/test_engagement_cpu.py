"""Certify engagement on the first live sample rather than capture warmups, using current component
records.
"""

from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.sglang import engagement


def test_first_live_sampling_checks_after_sample_once(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    calls = []
    monkeypatch.setattr(engagement, "check_engagement", lambda *a, **kw: calls.append("check"))
    sample = engagement.after_sampling(lambda logits, batch: calls.append("sample"), model)
    sample(None, SimpleNamespace(return_logprob=True))
    sample(None, SimpleNamespace(return_logprob=True))
    assert calls == ["sample", "check", "sample"]
    assert model._engagement_checked


def test_refused_sampling_never_latches(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())

    def refuse(*args, **kwargs):
        raise Refusal("engagement: expected negative")

    monkeypatch.setattr(engagement, "check_engagement", refuse)
    sample = engagement.after_sampling(lambda logits, batch: None, model)
    with pytest.raises(Refusal, match="engagement"):
        sample(None, SimpleNamespace(return_logprob=True))
    assert not model._engagement_checked


def test_a_step_without_logprobs_does_not_skip_the_later_logprobs_check(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    checked = []

    def verify(*args, **kwargs):
        checked.append(kwargs["logprobs_requested"])
        if kwargs["logprobs_requested"]:
            raise Refusal("engagement.logprobs.log_softmax: did not run")

    monkeypatch.setattr(engagement, "check_engagement", verify)
    sample = engagement.after_sampling(lambda logits, batch: None, model)
    sample(None, SimpleNamespace(return_logprob=False))
    sample(None, SimpleNamespace(return_logprob=False))
    assert model._engagement_checked
    with pytest.raises(Refusal, match="log_softmax"):
        sample(None, SimpleNamespace(return_logprob=True))
    with pytest.raises(Refusal, match="log_softmax"):
        sample(None, SimpleNamespace(return_logprob=True))
    assert checked == [False, True, True]
