"""Mandatory exact pre-update rollout/trainer score gate."""

import torch

from isoexec.checks import Refusal


def require_comparison(batch, logprobs):
    if batch.get("rollout_logprobs") is None or logprobs is None:
        raise Refusal("trainer.enable_isoexec requires rollout_logprobs and a pre-update policy forward")
    if not bool((batch["loss_mask"] > 0).any()):
        raise Refusal("trainer.enable_isoexec has no trainable response tokens to audit")


def check_difference(difference):
    if not bool(torch.isfinite(difference).all()) or bool((difference != 0).any()):
        raise Refusal(
            "scoring: trainer.enable_isoexec requires exact-zero pre-update rollout/trainer logprob differences"
        )


def check_training_batch(batch, logprobs, difference):
    """Keep the SkyRL gate API without capturing operands or exporting model weights."""
    require_comparison(batch, logprobs)
    check_difference(difference)
