"""The live sampling boundary excludes warmups and latches only a successful check."""

from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.vllm import engagement


def _runner(model, max_num_logprobs=1, execute_model_state=None):
    return SimpleNamespace(
        execute_model_state=execute_model_state,
        input_batch=SimpleNamespace(
            sampling_metadata=SimpleNamespace(
                max_num_logprobs=max_num_logprobs,
                logprob_token_ids=None,
            )
        ),
        get_model=lambda: model,
    )


def test_empty_state_skips_and_first_live_sample_checks_once(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    calls = []
    monkeypatch.setattr(engagement, "check_engagement", lambda *a, **kw: calls.append("check"))

    @engagement.after_sampling
    def sample(runner):
        calls.append("sample")
        runner.execute_model_state = None
        return "output"

    runner = _runner(model)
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
        sample(_runner(model, execute_model_state=object()))
    assert not model._engagement_checked
    with pytest.raises(Refusal, match="engagement"):
        sample(_runner(model, None, object()))
    assert not model._engagement_checked
    assert not getattr(model, "_checked_without_logprobs", False)


@pytest.mark.parametrize("max_num_logprobs", [0, 1, -1])
def test_a_step_without_logprobs_does_not_skip_the_later_logprobs_check(monkeypatch, max_num_logprobs):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    checked = []
    logprobs_served = False

    def verify(*args, logprobs_requested=True, **kwargs):
        checked.append(logprobs_requested)
        if logprobs_requested and not logprobs_served:
            raise Refusal("engagement.logprobs: kernel did not run")

    monkeypatch.setattr(engagement, "check_engagement", verify)
    sample = engagement.after_sampling(lambda runner: "output")
    runner = _runner(model, None, object())
    sample(runner)
    sample(runner)
    assert checked == [False] and not model._engagement_checked
    runner.input_batch.sampling_metadata.max_num_logprobs = max_num_logprobs
    with pytest.raises(Refusal, match="kernel did not run"):
        sample(runner)
    assert not model._engagement_checked
    logprobs_served = True
    sample(runner)
    assert model._engagement_checked and checked == [False, True, True]


def test_logprobs_requested_is_read_before_sample_tokens(monkeypatch):
    model = SimpleNamespace(_engagement_checked=False, engagement_source=object())
    checked = []
    monkeypatch.setattr(
        engagement, "check_engagement", lambda *args, **kw: checked.append(kw["logprobs_requested"])
    )

    def native_sample(runner):
        runner.execute_model_state = None
        runner.input_batch.sampling_metadata.max_num_logprobs = None
        return "output"

    sample = engagement.after_sampling(native_sample)
    sample(_runner(model, 1, object()))
    assert checked == [True] and model._engagement_checked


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


def _score_model(monkeypatch):
    from isoexec.checks import engagement as census

    op, impl = "logprobs.log_softmax", "sm90_online_leaf8_v1"
    key = f"{op}:{impl}"
    counts = {"served": 0}
    monkeypatch.setitem(census.CENSUS, (op, impl), lambda: dict(counts))
    model = SimpleNamespace(
        _engagement_checked=False,
        _checked_without_logprobs=False,
        engagement_source=[SimpleNamespace(op=op, impl=impl, owned=False)],
        _isoexec_checks=SimpleNamespace(
            reached=frozenset({op}),
            engagement_floor={key: 0},
            engagement={},
            topology=SimpleNamespace(as_dict=dict),
        ),
    )
    return model, counts


def test_token_ids_only_requires_logprob_engagement(monkeypatch):
    model, counts = _score_model(monkeypatch)
    runner = _runner(model, None, object())
    runner.input_batch.sampling_metadata.logprob_token_ids = {0: [7]}
    sample = engagement.after_sampling(lambda runner: "output")

    with pytest.raises(Refusal, match="served 0 calls since install"):
        sample(runner)
    assert not model._engagement_checked
    assert not model._checked_without_logprobs

    counts["served"] = 1
    assert sample(runner) == "output"
    assert model._engagement_checked


@pytest.mark.parametrize(
    ("token_ids", "computed", "scheduled", "requires_logprobs"),
    [
        ([7, 8], 0, {"r": 2}, True),  # prompt rows remain and are scheduled
        ([7], 0, {"r": 1}, False),  # a one-token prompt has no scored row
        ([7, 8], 1, {"r": 1}, False),  # rows already computed
        ([7, 8], 0, {}, False),  # not scheduled this step
    ],
)
def test_prompt_logprobs_requires_only_positive_rows(
    monkeypatch, token_ids, computed, scheduled, requires_logprobs
):
    model, counts = _score_model(monkeypatch)
    runner = SimpleNamespace(
        get_model=lambda: model,
        num_prompt_logprobs={"r": 0},
        requests={
            "r": SimpleNamespace(
                prompt_token_ids=token_ids,
                num_computed_tokens=computed,
            )
        },
    )

    def native_prompt(runner, hidden_states, num_scheduled_tokens):
        runner.num_prompt_logprobs.clear()
        return "output"

    prompt = engagement.after_prompt_logprobs(native_prompt)
    if requires_logprobs:
        with pytest.raises(Refusal, match="served 0 calls since install"):
            prompt(runner, object(), scheduled)
        assert not model._engagement_checked
        assert not model._checked_without_logprobs

        runner.num_prompt_logprobs = {"r": 0}
        counts["served"] = 1

    assert prompt(runner, object(), scheduled) == "output"
    assert model._engagement_checked is requires_logprobs
