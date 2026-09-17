"""CPU contracts for the production V1 sampler full-row path."""

from __future__ import annotations

import pytest
import torch

from isoexec.runtimes.vllm import vllm_patches as patches


@pytest.fixture(autouse=True)
def reset_census(monkeypatch):
    monkeypatch.setattr(
        patches,
        "_CL_STATE",
        {"calls": 0, "rowinv_owned": 0, "incumbent": 0, "reported": 0},
    )


def test_rowinv_full_rows_are_returned_unchanged_with_the_engine_temperature():
    logits = torch.randn(2, 3, dtype=torch.bfloat16)
    rows = torch.randn(2, 7, dtype=torch.float32)
    temperature = torch.tensor(0.7, dtype=torch.float32)
    observed = {}

    def original(_logits):
        pytest.fail("the incumbent must not run when rowinv owns the result")

    def rowinv(value, *, src_dtype, reference, temperature):
        observed.update(value=value, src_dtype=src_dtype, reference=reference, temperature=temperature)
        return rows

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        original,
        rowinv,
        lambda value: value,
        lambda: temperature,
    )

    assert wrapped(logits) is rows
    assert observed["value"] is logits
    assert observed["src_dtype"] is torch.bfloat16
    assert observed["temperature"] is temperature
    assert patches.sampler_logprobs_census() == {
        "calls": 1,
        "rowinv_owned": 1,
        "incumbent": 0,
        "reported": 1,
    }


def test_rowinv_decline_falls_back_to_the_incumbent_once():
    logits = torch.randn(1, 3, dtype=torch.float32)
    incumbent = torch.randn(1, 3, dtype=torch.float32)
    calls = []

    def original(value):
        calls.append(value)
        return incumbent

    wrapped = patches._make_vllm_sampler_compute_logprobs(
        original,
        lambda *args, **kwargs: None,
        lambda value: value,
        lambda: None,
    )

    assert wrapped(logits) is incumbent
    assert calls == [logits]
    assert patches.sampler_logprobs_census() == {
        "calls": 1,
        "rowinv_owned": 0,
        "incumbent": 1,
        "reported": 1,
    }


def test_injected_installer_preserves_staticmethod_and_is_idempotent():
    class Sampler:
        @staticmethod
        def compute_logprobs(logits):
            return logits

    def rowinv(logits, **kwargs):
        return logits

    args = (Sampler, rowinv, lambda logits: logits, lambda: None)
    assert patches._install_vllm_sampler_compute_logprobs(*args)
    descriptor = Sampler.__dict__["compute_logprobs"]
    assert isinstance(descriptor, staticmethod)
    installed = descriptor.__func__
    assert getattr(installed, "_isoexec_rowinv_full_row_hook", False)
    assert patches._install_vllm_sampler_compute_logprobs(*args)
    assert Sampler.__dict__["compute_logprobs"].__func__ is installed
