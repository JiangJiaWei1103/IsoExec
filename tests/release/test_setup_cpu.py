"""Managed setup refusals and the dependency conflict check, without a GPU runtime."""
import json
import tomllib
from types import SimpleNamespace

import pytest

from check_runtime_dependency_conflicts import installed_conflicts, unknown
import setup_env


@pytest.fixture
def manifest():
    return tomllib.loads(setup_env.MANIFEST.read_text())


def write_receipt(root, manifest):
    root.mkdir()
    receipt = {'status': 'ENV_PASS', 'manifest_digest': setup_env.manifest_digest(manifest), 'dev': True,
               'wheel': None, 'wheel_sha256': None, 'skyrl': str(root / 'skyrl'), 'packages': []}
    (root / 'receipt.json').write_text(json.dumps(receipt))
    return receipt


def test_nonempty_root_without_receipt_is_kept(tmp_path):
    kept = tmp_path / 'root/venv/keep'
    kept.parent.mkdir(parents=True)
    kept.write_text('user data')
    assert setup_env.main(['--root', str(tmp_path / 'root'), '--dev']) == 1
    assert kept.read_text() == 'user data' and not (tmp_path / 'root/receipt.json').exists()


def test_rerun_with_another_install_keeps_the_receipt(tmp_path, manifest):
    receipt = write_receipt(tmp_path / 'root', manifest)
    wheel = tmp_path / 'isoexec-0.1.0-py3-none-any.whl'
    wheel.write_bytes(b'another wheel')
    assert setup_env.main(['--root', str(tmp_path / 'root'), '--wheel', str(wheel)]) == 1
    assert json.loads((tmp_path / 'root/receipt.json').read_text()) == receipt


def test_failed_check_removes_the_receipt(tmp_path, manifest):
    # This root has no managed venv, so the check fails on any host.
    write_receipt(tmp_path / 'root', manifest)
    assert setup_env.main(['--root', str(tmp_path / 'root'), '--check-only']) == 1
    assert not (tmp_path / 'root/receipt.json').exists()


def test_only_conflicts_listed_in_the_manifest_pass(manifest):
    def dist(name, version, *requires):
        return SimpleNamespace(metadata={'Name': name}, version=version, requires=list(requires))
    installed = [dist('skyrl', '0.1.0', 'transformers>=5.6.1,<=5.16.1'), dist('transformers', '5.22.0'),
                 dist('vllm', '0.30.0', 'torch==2.9.0', 'pytest; extra == "test"'), dist('torch', '2.13.0')]
    assert unknown(installed_conflicts(installed), manifest['metadata_conflicts']) == [
        {'package': 'vllm', 'requirement': 'torch==2.9.0', 'installed': '2.13.0'}]


def _fake_toolkit(root):
    (root / 'bin').mkdir(parents=True)
    nvcc = root / 'bin/nvcc'
    nvcc.write_text('#!/bin/sh\n')
    nvcc.chmod(0o755)
    return root


@pytest.mark.parametrize('variable', ['CUDA_HOME', 'CUDA_PATH'])
def test_cuda_home_honors_the_environment_first(tmp_path, monkeypatch, manifest, variable):
    for name in ('CUDA_HOME', 'CUDA_PATH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, str(tmp_path / 'explicit'))
    monkeypatch.setenv('PATH', str(_fake_toolkit(tmp_path / 'on-path') / 'bin'))
    assert setup_env.cuda_home(manifest) == str(tmp_path / 'explicit')


def test_cuda_home_falls_back_to_nvcc_on_path(tmp_path, monkeypatch, manifest):
    for name in ('CUDA_HOME', 'CUDA_PATH'):
        monkeypatch.delenv(name, raising=False)
    toolkit = _fake_toolkit(tmp_path / 'toolkit')
    monkeypatch.setenv('PATH', str(toolkit / 'bin'))
    assert setup_env.cuda_home(manifest) == str(toolkit.resolve())


def test_cuda_home_without_a_toolkit_is_refused(tmp_path, monkeypatch, manifest):
    for name in ('CUDA_HOME', 'CUDA_PATH'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(setup_env.SetupError, match='set CUDA_HOME'):
        setup_env.cuda_home(manifest)


def test_the_cu13_cute_dsl_build_installs_after_the_base_build(manifest):
    """libs-base and libs-cu13 write the same paths; only a later, separate install makes cu13's win."""
    overrides = manifest['overrides']
    first = ' '.join(overrides['install'])
    assert 'nvidia-cutlass-dsl-libs-base==' in first and 'nvidia-cutlass-dsl-libs-cu13' not in first
    assert [line.split('==')[0] for line in overrides['install_last']] == ['nvidia-cutlass-dsl-libs-cu13']
    assert overrides['verify_intact'] == 'nvidia-cutlass-dsl-libs-cu13'


def test_install_overrides_runs_the_two_installs_in_order_then_checks_the_cu13_files(tmp_path, monkeypatch, manifest):
    calls = []

    def run(command, *, env=None, cwd=None, capture=False):
        calls.append([str(part) for part in command])
        return '0\n' if capture else ''

    monkeypatch.setattr(setup_env, 'run', run)
    setup_env.install_overrides(manifest, tmp_path, tmp_path / 'venv/bin/python', {})
    assert [c[2] for c in calls[:3]] == ['uninstall', 'install', 'install']
    assert calls[1][-1].endswith('overrides.txt') and calls[2][-1].endswith('overrides-last.txt')
    assert 'libs-cu13' in (tmp_path / 'overrides-last.txt').read_text()
    assert 'libs-cu13' not in (tmp_path / 'overrides.txt').read_text()
    assert calls[3][-1] == 'nvidia-cutlass-dsl-libs-cu13'

    monkeypatch.setattr(setup_env, 'run', lambda command, **k: '3 a.py b.py c.py\n' if k.get('capture') else '')
    with pytest.raises(setup_env.SetupError, match='overwritten'):
        setup_env.install_overrides(manifest, tmp_path, tmp_path / 'venv/bin/python', {})
