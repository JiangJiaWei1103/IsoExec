"""The packed-token boundary preserves verl's loss alignment and IsoExec scoring."""
import math

import torch
from verl.utils import tensordict_utils as tu

from .config import IntegrationError

# Match the SkyRL boundary: retain raw head precision and promote bounded row
# blocks for scoring, including its backward. Vocabulary arithmetic stays FP32.
_SCORE_CHUNK_SIZE = 1024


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
    entropy = tu.get_non_tensor_data(batch, key="calculate_entropy", default=False)
    sum_squared = tu.get_non_tensor_data(batch, key="calculate_sum_pi_squared", default=False)
    if entropy or sum_squared:
        from isoexec.ops.logprobs.temperature import temperature_divide
        if unified.cfg.padded_vocab != unified.cfg.vocab:
            raise IntegrationError("model.padded_vocab: policy statistics require an unpadded vocabulary")
        from .policy_stats import policy_statistics
        group = unified.placement.tp.group if unified.placement.tp.size > 1 else None
    parts = {}
    if log_probs is None:
        parts["log_probs"] = []
    if entropy:
        parts["entropy"] = []
    if sum_squared:
        parts["sum_pi_squared"] = []
    if parts:
        # Optional statistics retain their original shared FP32 graph: ATen's
        # reductions need not be bitwise invariant to a different row count.
        # The usual logprob-only training path bounds each scoring allocation.
        chunk_size = max(1, logits.shape[0]) if entropy or sum_squared else _SCORE_CHUNK_SIZE
        for raw, target in zip(logits.split(chunk_size), targets.split(chunk_size)):
            chunk = raw.float().contiguous()
            if log_probs is None:
                parts["log_probs"].append(unified.compute_logprobs(chunk, target, temperature))
            if entropy or sum_squared:
                scaled = temperature_divide(chunk, temperature)
                entropy_value, squared_value = policy_statistics(
                    scaled, group, entropy=entropy, sum_squared=sum_squared)
                if entropy:
                    parts["entropy"].append(entropy_value)
                if sum_squared:
                    parts["sum_pi_squared"].append(squared_value)
    values = {key: chunks[0] if len(chunks) == 1 else torch.cat(chunks) for key, chunks in parts.items()}
    if log_probs is not None:
        values["log_probs"] = log_probs
    return {key: torch.nested.nested_tensor_from_jagged(value, offsets) for key, value in values.items()}
