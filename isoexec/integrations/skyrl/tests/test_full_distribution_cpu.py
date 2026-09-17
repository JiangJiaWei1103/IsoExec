from types import SimpleNamespace

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.skyrl import scoring


class _Stage:
    def compute_full_logprobs_for_check(self, logits, temperature):
        assert temperature == 1.0
        return logits.contiguous(), torch.tensor(1.0, dtype=torch.float32)


def _case(monkeypatch):
    monkeypatch.setattr(scoring, "_find_isoexec_stage", lambda actor_module: _Stage())
    wrapper = SimpleNamespace(actor_module=[object()])
    sequences = torch.tensor(
        [
            [10, 11, 12, 1, 2],
            [0, 0, 20, 21, 2],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    mask = torch.tensor([[1, 1], [0, 1]], dtype=torch.float32)
    selected_rows = torch.tensor(
        [
            [-3.0, -1.0, -2.0],
            [-4.0, -3.0, -1.0],
            [-5.0, -4.0, -2.0],
        ],
        dtype=torch.float32,
    )
    logits = torch.zeros((1, 8, 3), dtype=torch.float32)
    logits[0, torch.tensor([2, 3, 6])] = selected_rows
    rollout_rows = torch.zeros((2, 2, 3), dtype=torch.float32)
    rollout_rows[mask > 0] = selected_rows
    rollout_logprobs = torch.zeros((2, 2), dtype=torch.float32)
    sampled_tokens = sequences[:, -2:][mask > 0]
    rollout_logprobs[mask > 0] = selected_rows.gather(-1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
    data = {
        "sequences": sequences,
        "attention_mask": attention_mask,
        "rollout_full_logprobs": rollout_rows,
        "full_logprob_mask": mask,
        "rollout_logprobs": rollout_logprobs,
        "sub_seq_lengths_list": None,
    }
    packed = SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 5, 8], dtype=torch.int32))
    return wrapper, logits, data, packed


def test_combined_skyrl_mapping_uses_isoexec_full_row_comparator(monkeypatch):
    wrapper, logits, data, packed = _case(monkeypatch)

    assert scoring.verify_full_distribution(wrapper, logits, data, packed) == 3


def test_combined_skyrl_mapping_accepts_empty_selected_microbatch(monkeypatch):
    wrapper, logits, data, packed = _case(monkeypatch)
    data["full_logprob_mask"].zero_()

    assert scoring.verify_full_distribution(wrapper, logits, data, packed) == 0


def test_combined_skyrl_mapping_rejects_one_bit_row_difference(monkeypatch):
    wrapper, logits, data, packed = _case(monkeypatch)
    data["rollout_full_logprobs"][0, 1, 0] = torch.nextafter(
        data["rollout_full_logprobs"][0, 1, 0],
        torch.tensor(0.0),
    )

    with pytest.raises(Refusal, match="full_distribution.bits"):
        scoring.verify_full_distribution(wrapper, logits, data, packed)


def test_combined_skyrl_mapping_rejects_sampled_scalar_mismatch(monkeypatch):
    wrapper, logits, data, packed = _case(monkeypatch)
    data["rollout_logprobs"][0, 0] = -99.0

    with pytest.raises(Refusal, match="sampled_link"):
        scoring.verify_full_distribution(wrapper, logits, data, packed)
