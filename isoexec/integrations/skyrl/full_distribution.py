"""Align and attach full-row evidence at SkyRL's native batch boundaries."""

import numpy as np
import torch


def attach_rollout_rows(training_input, generator_output, response_ids, response_width):
    """Pack per-sample rollout full logprobs into training inputs.

    Left padding turns per-sample ``[response_len, vocab_size]`` arrays into
    ``[batch_size, response_width, vocab_size]`` aligned layout.
    """
    full_logprobs = generator_output.get("rollout_full_logprobs")
    if full_logprobs is None or len(full_logprobs) != len(response_ids):
        raise ValueError("Missing rollout full logprobs")
    if any(
        not isinstance(sample_full_logprobs, np.ndarray)
        or sample_full_logprobs.dtype != np.float32
        or sample_full_logprobs.ndim != 2
        or sample_full_logprobs.shape[0] != len(sample_response_ids)
        or sample_full_logprobs.shape[1] == 0
        or not np.isfinite(sample_full_logprobs).all()
        for sample_full_logprobs, sample_response_ids in zip(full_logprobs, response_ids, strict=True)
    ):
        raise ValueError("Full logprobs must be finite float32 rows aligned with response tokens")

    batch_size = len(full_logprobs)
    vocab_size = full_logprobs[0].shape[1]
    if any(sample_full_logprobs.shape[1] != vocab_size for sample_full_logprobs in full_logprobs):
        raise ValueError("Full logprob rows must use one vocabulary size")
    if any(sample_full_logprobs.shape[0] > response_width for sample_full_logprobs in full_logprobs):
        raise ValueError(
            f"Full logprob rows exceed response_width={response_width}; refusing to drop response-token evidence"
        )
    aligned_full_logprobs = torch.zeros((batch_size, response_width, vocab_size), dtype=torch.float32, device="cpu")
    for sample_index, sample_full_logprobs in enumerate(full_logprobs):
        response_len = sample_full_logprobs.shape[0]
        if response_len:
            source_rows = sample_full_logprobs
            # Normal rollout arrays stay zero-copy; preserve per-sample copy for reversed views.
            if any(stride < 0 for stride in source_rows.strides):
                source_rows = source_rows.copy()
            padded_len = response_width - response_len
            aligned_full_logprobs[sample_index, padded_len:].copy_(torch.from_numpy(source_rows))
    training_input["rollout_full_logprobs"] = aligned_full_logprobs
    generator_output.pop("rollout_full_logprobs")
    training_input["sample_indices"] = torch.arange(len(response_ids), dtype=torch.long)


def attach_prescore_rows(training_input, data_fwd_pass):
    """Attach comparison evidence after reference forward, before policy forward."""
    if training_input.get("rollout_full_logprobs") is None or not bool(training_input["loss_mask"].any()):
        raise ValueError("Full comparison requires rollout rows and trainable tokens")
    for key in ("rollout_full_logprobs", "loss_mask", "rollout_logprobs"):
        data_fwd_pass[key] = training_input[key]
    if training_input.get("sample_indices") is not None:
        data_fwd_pass["sample_indices"] = training_input["sample_indices"]
    data_fwd_pass.metadata["global_step"] = training_input.metadata.get("global_step")
    from .online_prescore import begin_online_prescore

    begin_online_prescore(training_input, data_fwd_pass)


def release_prescore_rows(training_input, data_fwd_pass):
    """Release rows after the native blocking policy prescore has succeeded."""
    from .online_prescore import finish_online_prescore

    receipt = finish_online_prescore(training_input, data_fwd_pass)
    training_input.pop("rollout_full_logprobs")
    data_fwd_pass.pop("rollout_full_logprobs")
    training_input.pop("sample_indices", None)
    return int(receipt["rows"])
