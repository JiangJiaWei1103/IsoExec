"""Certify live sampling after the sampler has run, including graph replay steps."""

from functools import wraps

from ...checks.handshake import check_engagement


def after_sampling(sample, model):
    """Wrap this runner's bound sample method; graph warmups never enter it."""
    scores_checked = False

    @wraps(sample)
    def checked(logits_output, forward_batch):
        nonlocal scores_checked
        result = sample(logits_output, forward_batch)
        scores_requested = bool(forward_batch.return_logprob)
        if not model._engagement_checked or (scores_requested and not scores_checked):
            # ``engagement_source``, not ``model.table``: the table is the STACK tier's composition
            # and is ``None`` on the component tier, where the census is keyed on the records walked
            # off the placed tree. The wrapper asks its surface; this site asks the wrapper.
            check_engagement(model, model.engagement_source, side="engine", scores_requested=scores_requested)
            model._engagement_checked = True
            scores_checked |= scores_requested
        return result

    return checked
