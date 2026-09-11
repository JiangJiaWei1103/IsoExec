"""CPU boundary tests for the eager host's full-distribution check producer."""

from __future__ import annotations

import pytest
import torch

from isoexec.ops.logprobs import rowinv
from isoexec.runtimes.eager import host


def test_producer_carries_the_exact_fp32_temperature_tensor_used_for_divide(monkeypatch) -> None:
    seen: dict[str, torch.Tensor] = {}

    def divide(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        seen["temperature"] = temperature
        seen["grad_enabled"] = torch.tensor(torch.is_grad_enabled())
        return logits / temperature

    def observe(rows: torch.Tensor) -> torch.Tensor:
        seen["rows"] = rows
        return rows.clone()

    monkeypatch.setattr(host, "temperature_divide", divide)
    monkeypatch.setattr(rowinv, "rowinv_full_logprobs_for_check", observe)
    logits = torch.randn(3, 16, generator=torch.Generator().manual_seed(71), requires_grad=True)

    rows, temperature = host.compute_full_logprobs_for_check(logits, 0.7)

    assert temperature is seen["temperature"]
    assert temperature.dtype is torch.float32 and temperature.ndim == 0
    assert temperature.device == logits.device
    assert seen["rows"].dtype is torch.float32 and seen["rows"].is_contiguous()
    assert torch.equal(rows.view(torch.int32), seen["rows"].view(torch.int32))
    assert not bool(seen["grad_enabled"].item()) and not rows.requires_grad


def test_identity_temperature_still_has_an_explicit_producer_scalar(monkeypatch) -> None:
    seen: dict[str, torch.Tensor] = {}

    def observe(rows: torch.Tensor) -> torch.Tensor:
        seen["rows"] = rows
        return rows

    monkeypatch.setattr(rowinv, "rowinv_full_logprobs_for_check", observe)
    logits = torch.randn(2, 16, generator=torch.Generator().manual_seed(72))

    rows, temperature = host.compute_full_logprobs_for_check(logits, 1.0)

    assert temperature.dtype is torch.float32 and temperature.ndim == 0
    assert int(temperature.view(torch.int32).item()) == 0x3F800000
    assert rows is logits and seen["rows"] is logits


def test_producer_rejects_a_non_scalar_temperature_before_observation(monkeypatch) -> None:
    called = False

    def observe(rows: torch.Tensor) -> torch.Tensor:
        nonlocal called
        called = True
        return rows

    monkeypatch.setattr(rowinv, "rowinv_full_logprobs_for_check", observe)
    with pytest.raises(ValueError, match="temperature must be a scalar"):
        host.compute_full_logprobs_for_check(torch.randn(2, 16), torch.tensor([0.7]))
    assert not called


@pytest.mark.parametrize("temperature", [0.0, -0.1, float("inf"), float("-inf"), float("nan")])
def test_producer_rejects_a_non_positive_or_non_finite_temperature_before_observation(
    temperature: float, monkeypatch
) -> None:
    called = False

    def observe(rows: torch.Tensor) -> torch.Tensor:
        nonlocal called
        called = True
        return rows

    monkeypatch.setattr(rowinv, "rowinv_full_logprobs_for_check", observe)
    with pytest.raises(ValueError, match="temperature must be finite and positive"):
        host.compute_full_logprobs_for_check(torch.randn(2, 16), temperature)
    assert not called
