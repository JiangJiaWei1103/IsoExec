"""The SM90 adapter uses its owned FLA loader and propagates admission failures."""

import pytest

from isoexec.ops.gdn.gdn_sm90 import gdn_fla_backward, integration


@pytest.fixture(autouse=True)
def _fresh_loader():
    integration._fla_chunk.cache_clear()
    yield
    integration._fla_chunk.cache_clear()


def test_owned_loader_result_is_cached(monkeypatch):
    calls = []
    kernel = object()

    def load():
        calls.append(True)
        return kernel

    monkeypatch.setattr(gdn_fla_backward, "get_fla_chunk_backward", load)
    assert integration._fla_chunk() is kernel
    assert integration._fla_chunk() is kernel
    assert calls == [True]


def test_owned_loader_error_propagates_without_fallback_import(monkeypatch):
    import importlib

    failure = RuntimeError("FLA warmup failed")

    def load():
        raise failure

    def alternate_import(*args, **kwargs):
        raise AssertionError("the adapter must not bypass its owned loader")

    monkeypatch.setattr(gdn_fla_backward, "get_fla_chunk_backward", load)
    monkeypatch.setattr(importlib, "import_module", alternate_import)
    with pytest.raises(RuntimeError) as caught:
        integration._fla_chunk()
    assert caught.value is failure
