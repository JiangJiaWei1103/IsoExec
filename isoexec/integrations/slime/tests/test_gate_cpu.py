import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.slime.gate import check_training_batch


def _batch():
    return {
        "rollout_log_probs": [torch.tensor([-1.0, -2.0]), torch.tensor([-3.0])],
        # The masked second token deliberately differs and must not affect exact equality.
        "log_probs": [torch.tensor([-1.0, 99.0]), torch.tensor([-3.0])],
        "loss_masks": [torch.tensor([1, 0]), torch.tensor([1])],
        "weight_versions": [["run:1"], ["run:1"]],
        "response_lengths": [2, 1],
    }


def test_gate_accepts_exact_valid_scores_from_one_weight_version():
    receipt = check_training_batch(_batch(), "run:1")

    assert receipt == {
        "weight_version": "run:1",
        "isoexec/logprob_max_abs": 0.0,
        "isoexec/verified_tokens": 2,
    }


@pytest.mark.parametrize(
    ("versions", "expected", "message"),
    [
        ([[], ["run:1"]], "run:1", "exactly one weight_version"),
        ([["run:1"], ["run:2"]], "run:1", "mixed or missing"),
        ([["run:1"], ["run:1"]], "run:2", "trainer weight_version"),
    ],
)
def test_gate_rejects_missing_mixed_or_stale_versions(versions, expected, message):
    batch = _batch()
    batch["weight_versions"] = versions

    with pytest.raises(Refusal, match=message):
        check_training_batch(batch, expected)


@pytest.mark.parametrize("failure", ["missing", "shape", "dtype", "nonfinite", "empty"])
def test_gate_rejects_invalid_score_evidence(failure):
    batch = _batch()
    match failure:
        case "missing":
            del batch["log_probs"]
            message = "missing fields"
        case "shape":
            batch["log_probs"][0] = torch.tensor([-1.0])
            message = "shapes"
        case "dtype":
            batch["rollout_log_probs"][0] = batch["rollout_log_probs"][0].double()
            message = "score dtypes"
        case "nonfinite":
            batch["rollout_log_probs"][0][0] = torch.nan
            message = "non-finite"
        case "empty":
            batch["loss_masks"] = [torch.tensor([0, 0]), torch.tensor([0])]
            message = "no valid response tokens"

    with pytest.raises(Refusal, match=message):
        check_training_batch(batch, "run:1")


def test_gate_reports_the_first_exact_mismatch():
    batch = _batch()
    batch["log_probs"][1][0] = -4.0

    with pytest.raises(Refusal, match=r"first mismatch at sample=1, token=0; max_abs=1\.0"):
        check_training_batch(batch, "run:1")
