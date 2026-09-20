"""Full-row alignment and lifetime at the native prescore boundary."""

import numpy as np
import pytest
import torch

from isoexec.integrations.skyrl.full_distribution import (
    attach_prescore_rows,
    attach_rollout_rows,
    release_prescore_rows,
)


class Batch(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metadata = {}


def test_rollout_rows_are_copied_and_left_padded_without_reordering():
    short = np.array([[-1.0, -2.0]], dtype=np.float32)
    long = np.array([[-3.0, -4.0], [-5.0, -6.0]], dtype=np.float32)
    generated = {"rollout_full_logprobs": [short, long], "other": 9}
    training = Batch()
    attach_rollout_rows(training, generated, [[10], [11, 12]], response_width=2)
    assert generated == {"other": 9}
    assert training["sample_indices"].tolist() == [0, 1]
    torch.testing.assert_close(
        training["rollout_full_logprobs"],
        torch.tensor([[[0.0, 0.0], [-1.0, -2.0]], [[-3.0, -4.0], [-5.0, -6.0]]]),
    )
    training["rollout_full_logprobs"][0, 1, 0] = -9.0
    assert short[0, 0] == -1.0


@pytest.mark.parametrize(
    "rows,ids",
    [
        ([np.ones((1, 2), dtype=np.float64)], [[10]]),
        ([np.array([[np.nan, 0.0]], dtype=np.float32)], [[10]]),
        ([np.ones((2, 2), dtype=np.float32)], [[10]]),
        ([np.empty((1, 0), dtype=np.float32)], [[10]]),
    ],
)
def test_invalid_rollout_rows_are_not_attached(rows, ids):
    training = Batch()
    generated = {"rollout_full_logprobs": rows}
    with pytest.raises(ValueError, match="finite float32 rows aligned"):
        attach_rollout_rows(training, generated, ids, response_width=2)
    assert training == {}
    assert "rollout_full_logprobs" in generated


def test_prescore_rows_keep_sample_identity_and_are_released_after_online_gate(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "isoexec.integrations.skyrl.online_prescore.begin_online_prescore",
        lambda training, forward: calls.append(("begin", training, forward)),
    )
    monkeypatch.setattr(
        "isoexec.integrations.skyrl.online_prescore.finish_online_prescore",
        lambda training, forward: calls.append(("finish", training, forward)) or {"rows": 3},
    )
    training = Batch(
        rollout_full_logprobs=torch.ones((2, 2, 3)),
        rollout_logprobs=torch.ones((2, 2)),
        loss_mask=torch.tensor([[0, 1], [1, 1]]),
        sample_indices=torch.tensor([6, 7]),
    )
    training.metadata["global_step"] = 4
    forward = Batch()
    attach_prescore_rows(training, forward)
    assert forward["rollout_full_logprobs"] is training["rollout_full_logprobs"]
    assert forward["sample_indices"].tolist() == [6, 7]
    assert forward.metadata["global_step"] == 4
    assert release_prescore_rows(training, forward) == 3
    assert [call[0] for call in calls] == ["begin", "finish"]
    assert "rollout_full_logprobs" not in training
    assert "rollout_full_logprobs" not in forward
    assert "sample_indices" not in training


@pytest.mark.parametrize("rows", [None, torch.ones((1, 1, 3))])
def test_missing_rows_or_empty_loss_mask_refuse_before_dispatch(rows):
    training = Batch(loss_mask=torch.zeros((1, 1)))
    if rows is not None:
        training["rollout_full_logprobs"] = rows
    with pytest.raises(ValueError, match="rows and trainable tokens"):
        attach_prescore_rows(training, Batch())
