import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def capture(monkeypatch, tmp_path):
    from isoexec.debug.refusal import capture as module

    monkeypatch.setattr(module, "worker_inventory", lambda runner: {"schema": 1})
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(module, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(module, "engine_config", lambda runner: {})
    monkeypatch.setattr(module, "install_trace_hook", lambda: None)
    return module


def setup(capture):
    model = torch.nn.Linear(1, 1, bias=False)
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected, _ = capture.timed_hash(model.named_parameters())
    return model, runner, expected


def flip(model):
    model.weight.detach().view(torch.uint8).reshape(-1)[0] ^= 1


def raise_error(error):
    def fail(runner):
        raise error
    return fail


def test_post_sync_inventory_error_preserves_weight_dump(capture, monkeypatch, tmp_path):
    model, runner, expected = setup(capture)
    flip(model)
    error = ValueError("post-sync inventory schema fault")
    monkeypatch.setattr(capture, "worker_inventory", raise_error(error))
    with pytest.raises(ValueError) as caught:
        capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    assert caught.value is error
    path = next(tmp_path.glob("run/.engine/step1/rank*"))
    report = json.loads((path / "post-sync.json").read_text())
    assert report["sync_mismatches"] and report["post_sync"]
    assert report["post_sync_runtime"]["error"] == f"ValueError: {error}"
    assert (path / "post-sync-weights.pt").is_file()
    assert (path / "mismatch").is_file()


def test_pre_sleep_inventory_error_preserves_trace_and_weight_dump(capture, monkeypatch):
    model, runner, expected = setup(capture)
    step = capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    step.trace.append({"scheduler_step": 0})
    flip(model)
    error = ValueError("pre-sleep inventory schema fault")
    monkeypatch.setattr(capture, "worker_inventory", raise_error(error))
    with pytest.raises(ValueError) as caught:
        step.end()
    assert caught.value is error
    report = json.loads((step.path / "pre-sleep.json").read_text())
    assert report["verdict"] == "corrupted-during-generation"
    assert report["generation_mismatches"] and report["pre_sleep"]
    assert report["pre_sleep_runtime"]["error"] == f"ValueError: {error}"
    assert report["trace"]["steps"] == 1 and Path(report["trace"]["path"]).is_file()
    assert (step.path / "pre-sleep-weights.pt").is_file()


def test_secondary_write_error_does_not_replace_inventory_error(capture, monkeypatch):
    step = object.__new__(capture.EngineCapture)
    step.report, step.runner = {}, object()
    error = ValueError("inventory schema fault")
    monkeypatch.setattr(capture, "worker_inventory", raise_error(error))

    def write_fail(*args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(step, "_save", write_fail)
    with pytest.raises(ValueError) as caught:
        step._save_boundary("post-sync.json", "post_sync_runtime")
    assert caught.value is error
    assert any("disk unavailable" in note for note in error.__notes__)
