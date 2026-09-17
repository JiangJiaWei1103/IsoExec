"""Check the first completed live sampling step, outside graph capture and profiling.

vLLM's graph warmups call the model with attention metadata but never call
GPUModelRunner.sample_tokens. The live sampling method consumes execute_model_state;
an empty state is a transport-only step and carries no model execution to certify.

"""

from functools import wraps

from ...checks import Refusal
from ...checks.handshake import check_engagement


def after_sampling(sample_tokens):
    @wraps(sample_tokens)
    def checked(runner, *args, **kwargs):
        real_step = runner.execute_model_state is not None
        result = sample_tokens(runner, *args, **kwargs)
        if real_step:
            model = runner.get_model()
            if model is None:
                raise Refusal("engagement: vLLM sampling has no attached IsoExec model")
            if not model._engagement_checked:
                check_engagement(model, model.table, side="engine")
                model._engagement_checked = True
        return result

    checked._isoexec_engagement = True
    return checked


def install() -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    original = GPUModelRunner.sample_tokens
    if not getattr(original, "_isoexec_engagement", False):
        GPUModelRunner.sample_tokens = after_sampling(original)
