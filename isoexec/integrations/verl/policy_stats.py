"""Loss-only policy statistics over vocabulary shards, without gathering logits."""
import torch
import torch.distributed as dist


class _PolicyStatistics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, group, entropy, sum_squared):
        maximum = logits.max(dim=-1, keepdim=True).values
        if group is not None:
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        probabilities = logits - maximum
        probabilities.exp_()
        normalizer = probabilities.sum(dim=-1, keepdim=True)
        if group is not None:
            dist.all_reduce(normalizer, op=dist.ReduceOp.SUM, group=group)
        probabilities.div_(normalizer)
        moments = torch.empty((int(entropy) + int(sum_squared), logits.shape[0]),
                              dtype=logits.dtype, device=logits.device)
        if entropy:
            torch.sum(probabilities * logits, dim=-1, out=moments[0])
        if sum_squared:
            torch.sum(probabilities.square(), dim=-1, out=moments[int(entropy)])
        if group is not None:
            dist.all_reduce(moments, op=dist.ReduceOp.SUM, group=group)
        mean_logits = moments[0] if entropy else None
        squared_sum = moments[int(entropy)] if sum_squared else None
        ctx.save_for_backward(logits, probabilities, mean_logits, squared_sum)
        ctx.set_materialize_grads(False)
        value = (maximum + normalizer.log()).squeeze(-1) - mean_logits if entropy else None
        return value, squared_sum

    @staticmethod
    def backward(ctx, entropy_grad, squared_grad):
        logits, probabilities, mean_logits, squared_sum = ctx.saved_tensors
        gradient = torch.zeros_like(logits, dtype=logits.dtype, device=logits.device)
        if entropy_grad is not None:
            torch.sub(mean_logits.unsqueeze(-1), logits, out=gradient)
            gradient.mul_(probabilities).mul_(entropy_grad.unsqueeze(-1))
        if squared_grad is not None:
            term = probabilities - squared_sum.unsqueeze(-1)
            term.mul_(probabilities).mul_(2 * squared_grad.unsqueeze(-1))
            gradient.add_(term)
        return gradient, None, None, None


def policy_statistics(logits, group, *, entropy, sum_squared):
    """Compute requested global statistics; the caller owns objective temperature.

    Only row scalars cross TP: MAX, normalization SUM, and one bundled moment SUM.
    Backward never modifies the logits shared with the policy-logprob computation.
    """
    if not entropy and not sum_squared:
        return None, None
    return _PolicyStatistics.apply(logits, group, entropy, sum_squared)
