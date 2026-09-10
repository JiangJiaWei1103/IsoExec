"""The packed-token boundary preserves verl's loss alignment and IsoExec scoring."""
import math

import torch
from verl.utils import tensordict_utils as tu

from .config import IntegrationError


def packed_batch(batch):
    ids = batch["input_ids"]
    if not ids.is_nested:
        raise IntegrationError("input_ids: IsoExec expects verl's jagged packed sequences")
    offsets = ids.offsets()
    values = ids.values()
    temperature = batch["temperature"]
    if isinstance(temperature, torch.Tensor):
        if temperature.numel() == 0:
            raise IntegrationError("temperature: scoring requires a nonempty value")
        first = temperature.reshape(-1)[0]
        if not torch.all(temperature == first):
            raise IntegrationError("temperature: a packed IsoExec microbatch requires one sampling temperature")
        temperature = float(first.item())
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise IntegrationError(f"temperature={temperature}: scoring requires a positive temperature")
    # verl masks the final token of each sample. Like its native path, roll labels
    # globally; no vocabulary-sized target or per-sequence padding is allocated.
    return values, offsets, torch.roll(values, shifts=-1, dims=0), temperature


def score_outputs(unified, logits, targets, offsets, temperature, batch, *, log_probs=None):
    for name in ("distillation_use_topk", "distillation_only"):
        if tu.get_non_tensor_data(batch, key=name, default=False):
            raise IntegrationError(f"{name}=True is not supported by the IsoExec verl adapter")
    if log_probs is None:
        log_probs = unified.compute_logprobs(logits, targets, temperature)
    output = {"log_probs": torch.nested.nested_tensor_from_jagged(log_probs, offsets)}
    entropy = tu.get_non_tensor_data(batch, key="calculate_entropy", default=False)
    sum_squared = tu.get_non_tensor_data(batch, key="calculate_sum_pi_squared", default=False)
    if entropy or sum_squared:
        from isoexec.common.stack import temperature_divide
        scaled = temperature_divide(logits, temperature)
        if unified.cfg.padded_vocab != unified.cfg.vocab:
            raise IntegrationError("model.padded_vocab: policy statistics require an unpadded vocabulary")
        from .policy_stats import policy_statistics
        group = unified.placement.tp.group if unified.placement.tp.size > 1 else None
        entropy_value, squared_value = policy_statistics(scaled, group, entropy=entropy, sum_squared=sum_squared)
        if entropy:
            output["entropy"] = torch.nested.nested_tensor_from_jagged(entropy_value, offsets)
        if sum_squared:
            output["sum_pi_squared"] = torch.nested.nested_tensor_from_jagged(squared_value, offsets)
    return output
