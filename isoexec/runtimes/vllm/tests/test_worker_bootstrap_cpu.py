"""Explicit registration must bootstrap spawned workers without legacy flags."""
import pytest
from isoexec.runtimes.vllm import registration, vllm_plugin


def test_explicit_registration_exports_bootstrap_even_when_already_installed(monkeypatch):
    monkeypatch.delenv('VLLM_ISOEXEC_REGISTERED', raising=False)
    monkeypatch.setattr(registration, '_PLUGIN_INSTALLED', True)
    registration.register_plugin()
    import os
    assert os.environ['VLLM_ISOEXEC_REGISTERED'] == '1'


@pytest.mark.parametrize('legacy,explicit,expected', [('0', '1', True), ('1', '0', True), ('0', '0', False)])
def test_worker_plugin_accepts_explicit_or_legacy_marker(monkeypatch, legacy, explicit, expected):
    from isoexec.ops.moe_sm90 import param_storage
    from isoexec.runtimes.vllm import vllm_patches
    monkeypatch.setenv('ISOEXEC', legacy)
    monkeypatch.setenv('VLLM_ISOEXEC_REGISTERED', explicit)
    monkeypatch.setattr(vllm_plugin, '_installed', False)
    calls = []
    monkeypatch.setattr(registration, 'register_plugin', lambda: calls.append('registered'))
    monkeypatch.setattr(param_storage, 'set_buffer_allocator', lambda fn: calls.append('allocator'))
    monkeypatch.setattr(vllm_patches, 'neutralize_vllm_nccl_channel_pin', lambda: None)
    vllm_plugin.register()
    assert calls == (['allocator', 'registered'] if expected else [])
