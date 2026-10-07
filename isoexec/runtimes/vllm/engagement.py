"""Gate every native execution and check the first completed live step."""

from functools import wraps
from importlib import import_module

from isoexec.checks import Refusal
from isoexec.checks.handshake import check_engagement
from isoexec.runtimes.host_protocol import ExecutionReadyHost


def _check_once(runner, boundary: str, *, logprobs_requested: bool = True) -> None:
    model = runner.get_model()
    if model is None:
        raise Refusal(f"engagement: vLLM {boundary} has no attached IsoExec model")
    if model._engagement_checked or (
        not logprobs_requested and getattr(model, "_checked_without_logprobs", False)
    ):
        return
    check_engagement(
        model, model.engagement_source, side="engine", logprobs_requested=logprobs_requested
    )
    if logprobs_requested:
        model._engagement_checked = True
    else:
        # Do not set _engagement_checked: logprobs.log_softmax hasn't been checked yet.
        model._checked_without_logprobs = True


def after_sampling(sample_tokens):
    @wraps(sample_tokens)
    def checked(runner, *args, **kwargs):
        real_step = runner.execute_model_state is not None
        # sample_tokens clears execute_model_state and may rewrite the batch,
        # so read max_num_logprobs first. None = no logprobs asked; 0 still asks.
        logprobs_requested = (
            runner.input_batch.sampling_metadata.max_num_logprobs is not None
            if real_step else False
        )
        result = sample_tokens(runner, *args, **kwargs)
        if real_step:
            _check_once(runner, "sampling", logprobs_requested=logprobs_requested)
        return result

    setattr(checked, "_isoexec_engagement", True)
    return checked


def after_stage_forward(execute_model, stage_output):
    """Check a non-last pipeline stage when its live forward hands ``stage_output`` to the next stage."""

    @wraps(execute_model)
    def checked(runner, *args, **kwargs):
        # CUDA graph replay bypasses Python stage entrypoints. The native runner
        # must therefore check its owner before entering either replay or eager
        # execution, including models whose engagement check already succeeded.
        model = runner.get_model()
        if isinstance(model, ExecutionReadyHost):
            model.require_execution_ready()
        result = execute_model(runner, *args, **kwargs)
        if isinstance(result, stage_output):
            _check_once(runner, "pipeline stage forward")
        return result

    setattr(checked, "_isoexec_engagement", True)
    return checked


def install() -> None:
    IntermediateTensors = import_module("vllm.sequence").IntermediateTensors
    GPUModelRunner = import_module("vllm.v1.worker.gpu_model_runner").GPUModelRunner

    original = GPUModelRunner.sample_tokens
    if not getattr(original, "_isoexec_engagement", False):
        GPUModelRunner.sample_tokens = after_sampling(original)
    forward = GPUModelRunner.execute_model
    if not getattr(forward, "_isoexec_engagement", False):
        GPUModelRunner.execute_model = after_stage_forward(forward, IntermediateTensors)
