"""Align and attach full-row evidence at SkyRL's native batch boundaries."""

import numpy as np
import torch


def attach_rollout_rows(training_input, generator_output, response_ids, response_width):
    """Copy response-aligned rows into the training batch's left-padded layout."""
    full_rows = generator_output.get("rollout_full_logprobs")
    if full_rows is None or len(full_rows) != len(response_ids):
        raise ValueError("Missing rollout full logprobs")
    if any(
        not isinstance(rows, np.ndarray)
        or rows.dtype != np.float32
        or rows.ndim != 2
        or len(rows) != len(ids)
        or rows.shape[1] == 0
        or not np.isfinite(rows).all()
        for rows, ids in zip(full_rows, response_ids, strict=True)
    ):
        raise ValueError("Full logprobs must be finite float32 rows aligned with response tokens")
    vocab_size = full_rows[0].shape[1]
    if any(rows.shape[1] != vocab_size for rows in full_rows):
        raise ValueError("Full logprob rows must use one vocabulary size")
    training_input["rollout_full_logprobs"] = torch.stack(
        [
            torch.nn.functional.pad(torch.from_numpy(rows.copy()), (0, 0, response_width - len(rows), 0))
            for rows in full_rows
        ]
    )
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
