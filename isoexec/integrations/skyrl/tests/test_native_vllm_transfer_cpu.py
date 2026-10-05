"""Actual pinned SDK API seams with CPU collaborators, not NCCL/GPU proof."""

import pytest
import torch

from isoexec.runtimes.vllm.tests.test_v2_cpu import cached_author


def test_actual_native_nccl_endpoint_is_the_shared_trainer_init(monkeypatch: pytest.MonkeyPatch):
    native = pytest.importorskip('vllm.distributed.weight_transfer.nccl_common')
    from isoexec.integrations.skyrl.vllm import init_weight_transfer
    calls = []
    result = object()
    monkeypatch.setattr('isoexec.runtimes.vllm.nccl_channels.install_pynccl_channel_policy', lambda: None)
    monkeypatch.setattr(torch.accelerator, 'current_device_index', lambda: 0)
    monkeypatch.setattr(native, 'stateless_init_process_group', lambda *args:
                        calls.append(args) or result)
    request = {'master_address': 'localhost', 'master_port': 12345, 'world_size': 5}
    assert init_weight_transfer(request) is result
    assert calls == [('localhost', 12345, 0, 5, 0)]
    assert not torch.cuda.is_initialized()


def test_actual_native_cli_compilation_object_registers_v2(cached_author, monkeypatch: pytest.MonkeyPatch):
    native = pytest.importorskip('vllm.config')
    from isoexec.runtimes.vllm import registration, v2
    original = native.CompilationConfig(mode=0, cudagraph_mode='NONE',
                                        pass_config=native.PassConfig(enable_sp=True))
    monkeypatch.setattr(registration, 'register_plugin', lambda: None)
    result = v2.register_v2(cached_author, {}, checkpoint='unopened/checkpoint',
                            engine_kwargs={'tensor_parallel_size': 2, 'compilation_config': original},
                            engine_sp=True, cudagraph_mode='NONE')
    assert result['compilation_config']['pass_config']['enable_sp'] is True
    assert result['compilation_config']['cudagraph_mode'] == 'NONE'
    assert original.cudagraph_mode.name == 'NONE' and not torch.cuda.is_initialized()
