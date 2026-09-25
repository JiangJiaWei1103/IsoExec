"""A captured engine certifies its first live sample, not its graph warmups.

The census source is the wrapper's ``engagement_source`` and not its ``table``: the table is the
STACK tier's composition and is ``None`` on the component tier, where the census is keyed on the
records walked off the placed tree. The stand-in model below therefore carries that attribute, which
is the one thing ``after_sampling`` reads off the model besides the latch.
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


def test_unscored_warmup_defers_only_score_check_and_later_score_still_refuses(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    checked = []

    def verify(*args, **kwargs):
        checked.append(kwargs["scores_requested"])
        if kwargs["scores_requested"]:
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
