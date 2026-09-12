"""Own the live-sampling boundary, then check the first completed step.

vLLM's graph warmups call the model with attention metadata but never call
GPUModelRunner.sample_tokens. The live sampling method consumes execute_model_state;
an empty state is a transport-only step and carries no model execution to certify.

The same method is the full-distribution model-runner seam: before the sampler it
can snapshot request/position/discard identity and the grammar input; after the
sampler it can bind the final emitted action and reported sampled logprob.  The
inner ``Sampler.compute_logprobs`` hook contributes only the actual ``[N,V]``
tensor.  Keeping both halves around this already-inventoried public phase avoids a
second patch on the more volatile private ``GPUModelRunner._sample`` method.
"""

from functools import wraps

from ...checks import Refusal
from ...checks.handshake import check_engagement


def after_sampling(sample_tokens):
    @wraps(sample_tokens)
    def checked(runner, *args, **kwargs):
        from .full_distribution_capture import (
            enter_sample_tokens,
            fail_sample_tokens,
            finish_sample_tokens,
        )

        real_step = runner.execute_model_state is not None
        grammar_output = args[0] if args else kwargs.get("grammar_output")
        lease = enter_sample_tokens(runner, grammar_output)
        try:
            result = sample_tokens(runner, *args, **kwargs)
            finish_sample_tokens(lease, result)
            if real_step:
                model = runner.get_model()
                if model is None:
                    raise Refusal("engagement: vLLM sampling has no attached IsoExec model")
                if not model._engagement_checked:
                    check_engagement(model, model.table, side="engine")
                    model._engagement_checked = True
        except BaseException as error:
            # Capture bookkeeping must never replace a producer or engagement
            # exception, including one raised after the sampler was observed.
            try:
                fail_sample_tokens(lease, error)
            except Exception:
                pass
            raise
        return result

    checked._isoexec_engagement = True
    checked._isoexec_full_distribution_sample_tokens_context = True
    checked._isoexec_orig = sample_tokens
    return checked


def install() -> None:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    original = GPUModelRunner.sample_tokens
    if not getattr(original, "_isoexec_engagement", False):
        GPUModelRunner.sample_tokens = after_sampling(original)
