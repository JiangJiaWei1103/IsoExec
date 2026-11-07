"""The colocated offload returns the driver's grown local-memory reservation."""

from types import SimpleNamespace

import pytest

from isoexec.runtimes.megatron import residency


@pytest.fixture
def limits(monkeypatch):
    state = {"stack": 1024, "released": []}
    monkeypatch.setattr(residency, "stack_limit", lambda: state["stack"])

    def release(limit, reason=""):
        state["released"].append((state["stack"], limit))
        state["stack"] = min(state["stack"], limit)
        return 0

    monkeypatch.setattr(residency, "release_local_memory", release)
    return state


def test_offload_restores_the_build_time_stack_limit(limits):
    calls = []
    strategy = SimpleNamespace(offload_to_cpu=lambda *a, **k: calls.append((a, k)) or "done")
    worker = SimpleNamespace(strategy=strategy)
    residency.install(worker)
    residency.install(worker)  # idempotent: one wrapper

    limits["stack"] = 27936  # an autotune sweep launched a spilling config
    assert worker.strategy.offload_to_cpu("model", "optimizer", offload_model=True) == "done"
    assert calls == [(("model", "optimizer"), {"offload_model": True})]
    assert limits["released"] == [(27936, 1024)]
    assert limits["stack"] == 1024


def test_install_is_skipped_without_a_cuda_runtime(monkeypatch):
    def unavailable():
        raise RuntimeError("no CUDA runtime library is loaded in this process")

    monkeypatch.setattr(residency, "stack_limit", unavailable)
    offload = lambda: None
    worker = SimpleNamespace(strategy=SimpleNamespace(offload_to_cpu=offload))
    residency.install(worker)
    assert worker.strategy.offload_to_cpu is offload
