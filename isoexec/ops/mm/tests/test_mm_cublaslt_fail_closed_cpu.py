"""An admitted forward provider must not silently switch its rounding implementation."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.mm import mm_cublaslt as MC
from isoexec.ops.mm import mm_tiles


@pytest.fixture
def installed_provider(monkeypatch):
    calls = {"native": 0, "fallback": 0}
    failure = []

    def native(a, w, out):
        calls["native"] += 1
        if failure:
            raise failure[0]
        out.fill_(5)

    def fallback(a, b, bias=None):
        calls["fallback"] += 1
        return torch.full((a.shape[0], b.shape[1]), 7, dtype=a.dtype)

    monkeypatch.setenv("ISOEXEC_MM_CUBLASLT", "1")
    monkeypatch.setattr(mm_tiles, "install_mm_tiles", lambda: None)
    monkeypatch.setattr(MC, "_ext", lambda: SimpleNamespace(init=lambda: None, mm=native))
    monkeypatch.setattr(MC, "_admit_shapes", lambda ext: ({(4, 3)}, {}, []))
    monkeypatch.setattr(MC.seam, "install_vendored_mm", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for name, value in {
        "_WRAPPER": None, "_LOG_ONCE": True, "_EXT": None,
        "_ADMITTED": set(), "_CENSUS_SITES": {}, "_DROPPED": [],
        "_STATS": {"served": 0, "declined": 0},
    }.items():
        monkeypatch.setattr(MC, name, value)
    monkeypatch.setattr(MC.V, "matmul_persistent", fallback)
    monkeypatch.setattr(MC.V, "_isoexec_stock_matmul_persistent", fallback, raising=False)
    assert MC.install_mm_cublaslt()
    a = torch.ones((2, 4), dtype=torch.bfloat16)
    b = torch.ones((3, 4), dtype=torch.bfloat16).t()
    return MC.V.matmul_persistent, a, b, calls, failure


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError, torch.cuda.OutOfMemoryError])
def test_admitted_forward_error_propagates_without_alternate_provider(installed_provider, error_type):
    provider, a, b, calls, failure = installed_provider
    error = error_type("injected admitted forward failure")
    failure.append(error)
    with pytest.raises(error_type) as raised:
        provider(a, b)
    assert raised.value is error
    assert calls == {"native": 1, "fallback": 0}
    assert MC.cublaslt_census() == {"served": 0, "declined": 0}


def test_admitted_forward_success_preserves_native_output(installed_provider):
    provider, a, b, calls, _ = installed_provider
    assert torch.equal(provider(a, b), torch.full((2, 3), 5, dtype=torch.bfloat16))
    assert calls == {"native": 1, "fallback": 0}
    assert MC.cublaslt_census() == {"served": 1, "declined": 0}


@pytest.mark.parametrize("route", ["bias", "dtype", "shape", "weight_layout", "activation_layout"])
def test_nonadmitted_calls_keep_existing_provider_route(installed_provider, route):
    provider, a, b, calls, _ = installed_provider
    kwargs = {}
    if route == "bias":
        kwargs["bias"] = torch.zeros(3, dtype=a.dtype)
    elif route == "dtype":
        a, b = a.float(), b.float()
    elif route == "shape":
        b = torch.ones((4, 4), dtype=b.dtype).t()
    elif route == "weight_layout":
        b = b.contiguous()
    else:
        a = torch.ones((2, 8), dtype=a.dtype)[:, ::2]
    assert torch.equal(provider(a, b, **kwargs), torch.full((2, b.shape[1]), 7, dtype=a.dtype))
    assert calls == {"native": 0, "fallback": 1}
    assert MC.cublaslt_census() == {"served": 0, "declined": 1}


@pytest.mark.parametrize("stage", ["build", "init", "self_check", "empty_admission"])
def test_enabled_install_failure_refuses_and_can_retry(monkeypatch, stage):
    monkeypatch.setenv("ISOEXEC_MM_CUBLASLT", "1")
    monkeypatch.setattr(mm_tiles, "install_mm_tiles", lambda: None)
    monkeypatch.setattr(MC, "_WRAPPER", None)
    monkeypatch.setattr(MC, "_EXT", None)
    monkeypatch.setattr(MC, "_LOG_ONCE", True)
    monkeypatch.setattr(MC, "_ADMITTED", set())
    monkeypatch.setattr(MC, "_CENSUS_SITES", {})
    monkeypatch.setattr(MC, "_DROPPED", [])
    stock = lambda *args, **kwargs: None
    monkeypatch.setattr(MC.V, "matmul_persistent", stock)
    monkeypatch.setattr(MC.V, "_isoexec_stock_matmul_persistent", stock, raising=False)
    monkeypatch.setattr(MC.seam, "install_vendored_mm", lambda: None)
    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    error = RuntimeError("injected installation failure")

    def fail(*args):
        raise error

    extension = SimpleNamespace(init=fail if stage == "init" else lambda: None)
    monkeypatch.setattr(MC, "_ext", fail if stage == "build" else lambda: extension)
    monkeypatch.setattr(MC, "_admit_shapes", fail if stage == "self_check" else lambda ext: (set(), {}, []))
    expected = "no admitted shapes" if stage == "empty_admission" else "build/init" if stage in ("build", "init") else "self-check"
    with pytest.raises(RuntimeError, match=expected) as raised:
        MC.install_mm_cublaslt()
    if stage != "empty_admission":
        assert raised.value.__cause__ is error
    assert MC.V.matmul_persistent is stock
    assert released == ([True] if stage in ("self_check", "empty_admission") else [])

    # Failure does not leave a sticky disabled flag that silently returns False on retry.
    extension.init = lambda: None
    monkeypatch.setattr(MC, "_ext", lambda: extension)
    monkeypatch.setattr(MC, "_admit_shapes", lambda ext: ({(4, 3)}, {}, []))
    assert MC.install_mm_cublaslt()
    assert MC.V.matmul_persistent is MC._WRAPPER


def test_explicitly_disabled_install_does_not_build(monkeypatch):
    monkeypatch.setenv("ISOEXEC_MM_CUBLASLT", "0")
    monkeypatch.setattr(mm_tiles, "install_mm_tiles", lambda: None)

    def unexpected_build():
        raise AssertionError("disabled provider must not build")

    monkeypatch.setattr(MC, "_ext", unexpected_build)
    assert MC.install_mm_cublaslt() is False
