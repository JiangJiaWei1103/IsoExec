"""Filesystem completion markers must never certify a failed checkpoint write."""
from types import SimpleNamespace

import pytest

pytest.importorskip("verl.utils")

from isoexec.integrations.verl import checkpoint
from isoexec.integrations.verl.config import IntegrationError


def engine():
    return SimpleNamespace(optimizer=object(), lr_scheduler=object(),
                           checkpoint_config=SimpleNamespace(save_contents=["model", "optimizer", "extra"],
                                                             load_contents=["model", "optimizer", "extra"],
                                                             async_save=False),
                           engine_config=SimpleNamespace(strategy="fsdp2"))


def test_existing_completed_checkpoint_is_never_overwritten(tmp_path, monkeypatch):
    marker = tmp_path / "isoexec_complete"
    marker.write_text('{"step": 17}')
    calls = []
    monkeypatch.setattr(checkpoint, "_state", lambda model: calls.append(model))
    with pytest.raises(IntegrationError, match="overwrite a completed"):
        checkpoint.save(engine(), str(tmp_path), None, 18, 1)
    assert marker.read_text() == '{"step": 17}'
    assert not calls


def test_failed_state_write_never_publishes_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_state", lambda model: {})
    def fail(*args):
        raise OSError("storage unavailable")
    monkeypatch.setattr(checkpoint, "_save_state", fail)
    with pytest.raises(OSError, match="storage unavailable"):
        checkpoint.save(engine(), str(tmp_path), None, 18, 1)
    assert not (tmp_path / "isoexec_complete").exists()


def test_resume_refuses_missing_completion_before_reading_tensors(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(checkpoint, "_load_state", lambda *args: calls.append(args))
    with pytest.raises(IntegrationError, match="no completed"):
        checkpoint.load(engine(), str(tmp_path), None, False)
    assert not calls
