"""Device metadata caches retain live device switching, process isolation and validation."""

import torch

from isoexec.core import arch


def test_capability_cached_per_device_and_process(monkeypatch):
    calls = []
    index = [0]
    pid = [170]
    monkeypatch.setattr(arch.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: (_ for _ in ()).throw(AssertionError("hot availability query")))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: index[0])

    def capability(device):
        calls.append(device)
        return (9, 0) if device == 0 else (10, 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    for _ in range(20):
        assert arch.live_device_arch() == "sm90"
    index[0] = 1
    assert arch.live_device_arch() == "sm100"
    index[0] = 0
    assert arch.live_device_arch() == "sm90"
    pid[0] += 1
    assert arch.live_device_arch() == "sm90"
    assert calls == [0, 1, 0]


def test_replaced_capability_reader_cannot_use_a_stale_verdict(monkeypatch):
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert arch.device_capability(dev) == (9, 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert arch.device_capability(dev) == (12, 0)
