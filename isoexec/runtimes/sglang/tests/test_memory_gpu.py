"""GPU residency and captured-address proof for the scoped static snapshot."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_snapshot_retains_no_cuda_bytes_and_restores_graph_buffer(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt.managers.scheduler_components import weight_updater
    from isoexec.runtimes.sglang.memory import install_static_state_offload
    from isoexec.runtimes.sglang.wrapper import UnifiedModelSGLangWrapper
    monkeypatch.setattr(weight_updater, '_export_static_state', weight_updater._export_static_state)
    install_static_state_offload()
    model = UnifiedModelSGLangWrapper.__new__(UnifiedModelSGLangWrapper)
    torch.nn.Module.__init__(model)
    model.register_buffer('cpr_state', torch.full((16 * 1024 * 1024,), 3., device='cuda'))
    output = torch.empty(16, device='cuda')
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        output.copy_(model.cpr_state[:16] * 2)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.copy_(model.cpr_state[:16] * 2)
    before = torch.cuda.memory_allocated()
    snapshot = weight_updater._export_static_state(model)
    assert torch.cuda.memory_allocated() == before
    assert sum(t.numel() * t.element_size() for _, t in snapshot['buffers']) == 64 * 1024 * 1024
    assert all(t.device.type == 'cpu' for _, t in snapshot['buffers'])
    model.cpr_state.zero_()
    weight_updater._import_static_state(model, snapshot)
    graph.replay()
    assert torch.equal(output, torch.full_like(output, 6))
