"""Check the first completed live step, outside graph capture and profiling."""

from functools import wraps

from ...checks import Refusal
from ...checks.handshake import check_engagement


def _check_once(runner, boundary: str) -> None:
    model = runner.get_model()
    if model is None:
        raise Refusal(f"engagement: vLLM {boundary} has no attached IsoExec model")
    if not model._engagement_checked:
        # The composition this process installed, in whichever shape its model tier has it: the
        # engine's ``OpTable``, or the records walked off the placed component tree. The census only
        # reads the ``(op, impl)`` pairs out of it, which both state.
        check_engagement(model, model.engagement_source, side="engine")
        model._engagement_checked = True


def after_sampling(sample_tokens):
    @wraps(sample_tokens)
    def checked(runner, *args, **kwargs):
        real_step = runner.execute_model_state is not None
        result = sample_tokens(runner, *args, **kwargs)
        if real_step:
            _check_once(runner, "sampling")
        return result

    checked._isoexec_engagement = True
    return checked


def after_stage_forward(execute_model, stage_output):
    """Check a non-last pipeline stage when its live forward hands ``stage_output`` to the next stage."""

    @wraps(execute_model)
    def checked(runner, *args, **kwargs):
        result = execute_model(runner, *args, **kwargs)
        if isinstance(result, stage_output):
            _check_once(runner, "pipeline stage forward")
        return result

    checked._isoexec_engagement = True
    return checked


def install() -> None:
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    original = GPUModelRunner.sample_tokens
    if not getattr(original, "_isoexec_engagement", False):
        GPUModelRunner.sample_tokens = after_sampling(original)
    forward = GPUModelRunner.execute_model
    if not getattr(forward, "_isoexec_engagement", False):
        GPUModelRunner.execute_model = after_stage_forward(forward, IntermediateTensors)
