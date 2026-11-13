"""A persistent peer handshake cannot be reissued after a rank-local launcher error."""

import importlib
from types import SimpleNamespace

import pytest

FL = importlib.import_module("isoexec.ops.collectives.pik.fastlaunch")


class Kernel:
    def __init__(self):
        self.launches = 0
        self.params = ()
    def __getitem__(self, grid):
        def run(*args, **kwargs):
            assert "_strict_errors" not in kwargs
            self.launches += 1
        return run


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.setattr(FL, "_PINS", {})
    monkeypatch.setattr(FL, "_COUNTS", {name: 0 for name in FL._COUNTS})
    monkeypatch.setattr(FL, "_key", lambda *args: "class")
    monkeypatch.setattr(FL, "_enabled", lambda: True)
    monkeypatch.setattr(FL, "_capturing", lambda: False)


@pytest.mark.parametrize("strict", [True, False])
def test_pinned_runner_failure_never_retries_when_strict(launcher, strict):
    kernel = Kernel()
    attempts = []
    def failed_runner(*args):
        attempts.append("issued")
        raise RuntimeError("rank-local runner failure")
    FL._PINS["class"] = FL._Pin(failed_runner, [], (), kernel)
    if strict:
        with pytest.raises(RuntimeError, match="rank-local runner failure"):
            FL.launch(kernel, (1,), _strict_errors=True)
        assert kernel.launches == 0 and FL._COUNTS["fallback"] == 0
    else:
        FL.launch(kernel, (1,))
        assert kernel.launches == 1 and FL._COUNTS["fallback"] == 1
    assert attempts == ["issued"]


@pytest.mark.parametrize("strict", [True, False])
def test_post_launch_binding_error_is_fatal_only_when_strict(launcher, monkeypatch, strict):
    kernel = Kernel()
    def launched(*args):
        kernel.launches += 1
        return "jit", []
    def abi_error(*args):
        raise RuntimeError("ambiguous ABI binding")
    monkeypatch.setattr(FL, "_run_and_capture", launched)
    monkeypatch.setattr(FL, "_pin_from", abi_error)
    if strict:
        with pytest.raises(RuntimeError, match="ambiguous ABI binding"):
            FL.launch(kernel, (1,), _strict_errors=True)
        assert "class" not in FL._PINS
    else:
        FL.launch(kernel, (1,))
        assert isinstance(FL._PINS["class"], str)
    assert kernel.launches == 1


def test_runtime_launcher_keeps_policy_out_of_triton_kwargs(launcher, monkeypatch):
    direct = Kernel()
    FL.launch_runtime(direct, (1,), _strict_errors=True, num_warps=4)
    assert direct.launches == 1
    rebound = Kernel()
    rebound.params = (SimpleNamespace(num=0, do_not_specialize=True,
                                     is_constexpr=False, annotation_type="i32"),)
    policies = []
    monkeypatch.setattr(FL, "launch", lambda *args, **kwargs: policies.append(kwargs.pop("_strict_errors")))
    FL.launch_runtime(rebound, (1,), 16, _strict_errors=True, num_warps=4)
    assert policies == [True]
