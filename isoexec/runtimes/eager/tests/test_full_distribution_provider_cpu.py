"""The trainer observer must call the same selected full-row provider as vLLM."""

import pytest
import torch


def test_full_row_observer_uses_selected_provider_and_temperature(monkeypatch):
    from isoexec.ops import logprobs
    from isoexec.runtimes.eager.host import compute_full_logprobs_for_check

    seen = []

    def provider(logits, *, temperature):
        seen.append((logits.clone(), temperature.clone()))
        return torch.log_softmax(logits / temperature, dim=-1)

    monkeypatch.setattr(logprobs, "full_logprobs", provider)
    logits = torch.tensor([[1.0, 0.0, -2.0]], dtype=torch.float32)
    rows, temperature = compute_full_logprobs_for_check(logits, 0.7)
    assert len(seen) == 1
    assert torch.equal(seen[0][0], logits)
    assert temperature.dtype is torch.float32
    assert float(temperature) == pytest.approx(0.7)
    assert torch.equal(rows, torch.log_softmax(logits / temperature, dim=-1))


def test_full_row_observer_refuses_provider_decline(monkeypatch):
    from isoexec.ops import logprobs
    from isoexec.runtimes.eager.host import compute_full_logprobs_for_check

    monkeypatch.setattr(logprobs, "full_logprobs", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="selected logprobs provider declined"):
        compute_full_logprobs_for_check(torch.zeros(1, 64))


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_full_row_observer_refuses_invalid_temperature(temperature):
    from isoexec.runtimes.eager.host import compute_full_logprobs_for_check

    with pytest.raises(ValueError, match="finite and positive"):
        compute_full_logprobs_for_check(torch.zeros(1, 64), temperature)
