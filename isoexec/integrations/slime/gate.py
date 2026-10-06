"""Exact pre-update checks for slime rollout and trainer scores."""

from __future__ import annotations

import json
from typing import Any

import torch

from isoexec.checks import Refusal

_REQUIRED_FIELDS = ("rollout_log_probs", "log_probs", "loss_masks", "weight_versions", "response_lengths")


def check_training_batch(batch: dict[str, Any], expected_weight_version: str) -> dict[str, Any]:
    """Validate version identity and exact selected-token scores before training."""
    missing = [field for field in _REQUIRED_FIELDS if field not in batch]
    if missing:
        raise Refusal(f"slime pre-update gate: missing fields {missing}")

    sample_count = len(batch["response_lengths"])
    for field in _REQUIRED_FIELDS[:-1]:
        if len(batch[field]) != sample_count:
            raise Refusal(f"slime pre-update gate: {field} has {len(batch[field])} samples, expected {sample_count}")

    versions: set[str] = set()
    for sample_index, (response_length, sample_versions) in enumerate(
        zip(batch["response_lengths"], batch["weight_versions"], strict=True)
    ):
        if response_length == 0:
            continue
        if len(sample_versions) != 1:
            raise Refusal(
                "slime pre-update gate: every sample with response tokens must have exactly one "
                f"weight_version; sample {sample_index} has {sample_versions!r}"
            )
        versions.add(str(sample_versions[0]))
    if len(versions) != 1:
        raise Refusal(f"slime pre-update gate: batch has mixed or missing weight_versions {sorted(versions)}")
    [weight_version] = versions
    if weight_version != expected_weight_version:
        raise Refusal(
            f"slime pre-update gate: batch weight_version={weight_version!r}, "
            f"trainer weight_version={expected_weight_version!r}"
        )

    verified_tokens = 0
    for sample_index, (rollout, trainer, loss_mask, response_length) in enumerate(
        zip(
            batch["rollout_log_probs"],
            batch["log_probs"],
            batch["loss_masks"],
            batch["response_lengths"],
            strict=True,
        )
    ):
        expected_shape = (response_length,)
        shapes = (tuple(rollout.shape), tuple(trainer.shape), tuple(loss_mask.shape))
        if any(shape != expected_shape for shape in shapes):
            raise Refusal(f"slime pre-update gate: sample {sample_index} shapes={shapes}, expected {expected_shape}")
        if rollout.dtype != torch.float32 or trainer.dtype != torch.float32:
            raise Refusal(
                f"slime pre-update gate: sample {sample_index} score dtypes="
                f"({rollout.dtype}, {trainer.dtype}), expected torch.float32"
            )

        valid = loss_mask > 0
        rollout_valid = rollout[valid]
        trainer_valid = trainer[valid]
        if not bool(torch.isfinite(rollout_valid).all()) or not bool(torch.isfinite(trainer_valid).all()):
            raise Refusal(f"slime pre-update gate: sample {sample_index} has non-finite valid scores")
        mismatch_mask = valid & (rollout != trainer)
        if bool(mismatch_mask.any()):
            (mismatch_token_indices,) = torch.where(mismatch_mask)
            first_mismatch_token_index = int(mismatch_token_indices[0].item())
            max_abs = float((rollout_valid - trainer_valid).abs().max().item())
            raise Refusal(
                f"slime pre-update gate: first mismatch at sample={sample_index}, "
                f"token={first_mismatch_token_index}; max_abs={max_abs}"
            )
        verified_tokens += int(valid.sum())

    if verified_tokens == 0:
        raise Refusal("slime pre-update gate: no valid response tokens")
    return {
        "weight_version": weight_version,
        "isoexec/logprob_max_abs": 0.0,
        "isoexec/verified_tokens": verified_tokens,
    }


def rollout_data_postprocess(_args, rollout_id: int, rollout_data: dict[str, Any]) -> dict[str, Any]:
    """Run the exact gate after independent recomputation and before training."""
    from isoexec.checks.handshake import process_model, state_of

    model = process_model()
    if model is None:
        raise Refusal("slime pre-update gate: this trainer process has no IsoExec model")
    receipt = check_training_batch(rollout_data, state_of(model).weight_version)
    receipt["rollout_id"] = rollout_id
    print("ISOEXEC_SLIME_GATE=" + json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


__all__ = ["check_training_batch", "rollout_data_postprocess"]
