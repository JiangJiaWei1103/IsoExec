"""Actual pinned SDK API seams with CPU collaborators, not NCCL/GPU proof."""

import pytest
import torch

from isoexec.runtimes.vllm.tests.test_v2_cpu import cached_author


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
