"""Certify live sampling after the sampler has run, including graph replay steps."""

from functools import wraps

from isoexec.checks.handshake import check_engagement


def after_sampling(sample, model):
    """Wrap this runner's bound sample method; graph warmups never enter it."""
    logprobs_checked = False

    @wraps(sample)
    def checked(logits_output, forward_batch):
        nonlocal logprobs_checked
        result = sample(logits_output, forward_batch)
        logprobs_requested = bool(forward_batch.return_logprob)
        if not model._engagement_checked or (logprobs_requested and not logprobs_checked):
            check_engagement(
                model, model.engagement_source, side="engine", logprobs_requested=logprobs_requested
            )
            model._engagement_checked = True
            logprobs_checked |= logprobs_requested
        return result

    return checked
