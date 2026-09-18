"""Check the first completed live step, outside graph capture and profiling.

vLLM's graph warmups call the model with attention metadata but never call
GPUModelRunner.sample_tokens. The live sampling method consumes execute_model_state;
an empty state is a transport-only step and carries no model execution to certify.

A pipeline stage that is not the last never gets that far: ``GPUModelRunner.execute_model``
returns its residual stream (``IntermediateTensors``) to the worker, which sends it on, and
``execute_model_state`` stays empty. Its live boundary is that return -- profiling and graph
capture go through ``_dummy_run``, never through ``execute_model`` -- so the stage is checked there,
against the ops ``stage_reached_ops`` says it holds.
"""

from functools import wraps

from ...checks import Refusal
from ...checks.handshake import check_engagement


def _check_once(runner, boundary: str) -> None:
    model = runner.get_model()
    if model is None:
        raise Refusal(f"engagement: vLLM {boundary} has no attached IsoExec model")
    if not model._engagement_checked:
        check_engagement(model, model.table, side="engine")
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
