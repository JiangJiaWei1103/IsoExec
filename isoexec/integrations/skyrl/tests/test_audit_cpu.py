"""Strict score gate and compatibility boundaries, without capture side effects."""

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.skyrl import audit


def test_exact_zero_passes():
    audit.check_difference(torch.zeros(1024))


@pytest.mark.parametrize("value", [1e-9, -1e-9, float("nan"), float("inf"), -float("inf")])
def test_nonzero_or_nonfinite_refuses(value):
    with pytest.raises(Refusal, match="exact-zero"):
        audit.check_difference(torch.tensor([0.0, value]))


def test_training_gate_requires_no_capture_metadata_or_export(monkeypatch):
    batch = {"rollout_logprobs": torch.zeros(4), "loss_mask": torch.ones(4)}
    monkeypatch.setattr(torch, "save", lambda *args, **kwargs: pytest.fail("production gate exported tensors"))
    audit.check_training_batch(batch, torch.zeros(4), torch.zeros(4))
    with pytest.raises(Refusal, match="exact-zero"):
        audit.check_training_batch(batch, torch.ones(4), torch.ones(4))


def test_comparison_requires_both_operands_and_trainable_tokens():
    with pytest.raises(Refusal, match="requires rollout_logprobs"):
        audit.require_comparison({"rollout_logprobs": None}, torch.zeros(1))
    with pytest.raises(Refusal, match="requires rollout_logprobs"):
        audit.require_comparison({"rollout_logprobs": torch.zeros(1)}, None)
    with pytest.raises(Refusal, match="no trainable response tokens"):
        audit.require_comparison({"rollout_logprobs": torch.zeros(4), "loss_mask": torch.zeros(4)}, torch.zeros(4))


@pytest.mark.parametrize("difference", [1e-9, float("nan"), float("inf")])
def test_native_skyrl_scoring_refuses_before_training(difference):
    from types import SimpleNamespace

    trainer_module = pytest.importorskip("skyrl.train.trainer")
    events = []

    class Batch(dict):
        metadata = {"response_length": 2}

        def select(self, **kwargs):
            return self

    batch = Batch(
        sequences=torch.ones(1, 3, dtype=torch.long),
        attention_mask=torch.ones(1, 3),
        rollout_logprobs=torch.zeros(1, 2),
        loss_mask=torch.ones(1, 2),
    )

    def forward(*args, **kwargs):
        events.append("score")
        return torch.tensor([[0.0, difference]])

    trainer = SimpleNamespace(
        cfg=SimpleNamespace(enable_isoexec=True, trainer=SimpleNamespace(rollout_logprob_comparison="action")),
        has_critic=False,
        ref_model=None,
        _skip_policy_forward=lambda batch: False,
        _execute_forward_pass=forward,
        dispatch=SimpleNamespace(empty_cache=lambda: events.append("empty-cache")),
        all_metrics={},
    )
    with pytest.raises(Refusal, match="exact-zero"):
        trainer_module.RayPPOTrainer.fwd_logprobs_values_reward(trainer, batch)
        events.append("training")
    assert events == ["score", "empty-cache"]
