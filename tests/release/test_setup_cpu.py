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
