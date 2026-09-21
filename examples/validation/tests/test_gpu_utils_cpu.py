"""Shared gate headroom polling preserves timeout and lazy-import behavior."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

PATH = Path(__file__).parents[1] / "gpu_utils.py"
spec = importlib.util.spec_from_file_location("gate_gpu_utils", PATH)
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)


def test_import_needs_no_torch():
    code = "import runpy,sys;runpy.run_path(sys.argv[1]);assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-B", "-c", code, str(PATH)], check=True)


def test_headroom_becomes_available():
    reading = Mock(side_effect=[(1 << 20, 8 << 20), (4 << 20, 8 << 20)])
    logs = []
    with (
        patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=SimpleNamespace(mem_get_info=reading))}),
        patch.object(utils.time, "time", side_effect=[0, 1]),
        patch.object(utils.time, "sleep") as sleep,
    ):
        assert utils.wait_for_gpu(4, 10, log=logs.append) == 4
    sleep.assert_called_once_with(5)
    assert logs == ["GPU free=4 MiB of 8 MiB (wanted >= 4)"]


def test_timeout_returns_observed_headroom_without_extra_poll():
    reading = Mock(return_value=(1 << 20, 8 << 20))
    with (
        patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=SimpleNamespace(mem_get_info=reading))}),
        patch.object(utils.time, "time", side_effect=[0, 11]),
        patch.object(utils.time, "sleep") as sleep,
    ):
        assert utils.wait_for_gpu(4, 10, log=lambda _: None) == 1
    reading.assert_called_once()
    sleep.assert_not_called()
