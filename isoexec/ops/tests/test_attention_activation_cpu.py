"""Trainer attention must activate the declared FA3 implementation."""

import pytest
import torch
import torch.nn.attention as attention

from isoexec.ops.attention.megatron_varlen_attn import activate_trainer_flash_attention_impl
from isoexec.ops.attention.spec import FLASH_IMPL


def test_activation_selects_and_verifies_fa3(monkeypatch):
    selected = ["other"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(attention, "current_flash_attention_impl", lambda: selected[0], raising=False)
    monkeypatch.setattr(attention, "activate_flash_attention_impl", lambda impl: selected.__setitem__(0, impl),
                        raising=False)
    assert activate_trainer_flash_attention_impl() == FLASH_IMPL


def test_activation_refuses_missing_torch_api(monkeypatch):
    monkeypatch.delattr(attention, "activate_flash_attention_impl", raising=False)
    with pytest.raises(RuntimeError, match="requires torch's FA3 activation API"):
        activate_trainer_flash_attention_impl()


@pytest.mark.parametrize("available,capability", [(False, (9, 0)), (True, (8, 0))])
def test_activation_refuses_unsupported_device(monkeypatch, available, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(attention, "current_flash_attention_impl", lambda: "other", raising=False)
    monkeypatch.setattr(attention, "activate_flash_attention_impl", lambda impl: None, raising=False)
    with pytest.raises(RuntimeError, match="requires an SM90 or newer CUDA device"):
        activate_trainer_flash_attention_impl()


def test_activation_refuses_unsuccessful_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(attention, "current_flash_attention_impl", lambda: "other", raising=False)
    monkeypatch.setattr(attention, "activate_flash_attention_impl", lambda impl: None, raising=False)
    with pytest.raises(RuntimeError, match="but torch selected 'other'"):
        activate_trainer_flash_attention_impl()
