"""Validation failures must not be hidden by historical exemptions or stale reports."""

import importlib.util
from pathlib import Path

import pytest


def _runner():
    path = Path(__file__).resolve().parents[2] / 'examples' / 'validation' / 'validate_all.py'
    spec = importlib.util.spec_from_file_location('isoexec_validation_runner', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('rc,log,expected', [
    (0, '12 passed in 1.0s', 'PASS'),
    (1, 'FAILED ops/gdn/gdn_sm90/tests/test_native_conv_backward_cpu.py::test_native_conv_custom_function_backward_moves_served_census\n1 failed, 12 passed', 'FAIL'),
    (2, 'Interrupted: 1 error during collection', 'ERROR'),
    (5, 'no tests ran', 'ERROR'),
])
def test_cpu_exit_status(tmp_path, rc, log, expected):
    report = tmp_path / 'pytest.log'
    report.write_text(log)
    assert _runner().cpu_verdict(str(report), rc)[0] == expected


def test_nonzero_exit_overrides_pass_report(tmp_path):
    report = tmp_path / 'gate.json'
    report.write_text('{"GATE": "PASS"}')
    assert _runner().verdict_of({'verdict_json': str(report), 'verdict_key': 'GATE'}, 1)[0] == 'FAIL'


def test_cpu_uses_selected_interpreter_without_cuda(tmp_path):
    task = _runner().build_tasks(str(tmp_path), '/chosen/python', {'cpu'})[0]
    assert task['argv'][:3] == ['/chosen/python', '-m', 'pytest']
    assert task['env']['CUDA_VISIBLE_DEVICES'] == ''
