"""Static-state sleep snapshots are independent CPU copies; native models retain their exporter."""
import torch
import pytest
from types import SimpleNamespace
from isoexec.runtimes.sglang.wrapper import UnifiedModelSGLangWrapper


def test_scoped_sleep_snapshot_restores_buffers_in_place(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt.managers.scheduler_components import weight_updater
    from isoexec.runtimes.sglang.memory import install_static_state_offload
    native = weight_updater._export_static_state
    monkeypatch.setattr(weight_updater, '_export_static_state', native)
    install_static_state_offload()
    model = UnifiedModelSGLangWrapper.__new__(UnifiedModelSGLangWrapper)
    torch.nn.Module.__init__(model)
    model.register_buffer('cpr_state', torch.arange(12).reshape(3,4).float())
    pointer = model.cpr_state.data_ptr()
    saved = weight_updater._export_static_state(model)
    assert all(t.device.type == 'cpu' for _, t in saved['buffers'])
    assert saved['buffers'][0][1].data_ptr() != pointer
    expected = model.cpr_state.clone()
    model.cpr_state.zero_()
    weight_updater._import_static_state(model, saved)
    assert model.cpr_state.data_ptr() == pointer
    assert torch.equal(model.cpr_state, expected)
    installed = weight_updater._export_static_state
    install_static_state_offload()
    assert weight_updater._export_static_state is installed


def test_native_model_export_is_untouched(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt.managers.scheduler_components import weight_updater
    from isoexec.runtimes.sglang.memory import install_static_state_offload
    calls = []
    def native(model):
        calls.append(model)
        return {'native': True}
    monkeypatch.setattr(weight_updater, '_export_static_state', native)
    install_static_state_offload()
    model = torch.nn.Linear(2,2)
    assert weight_updater._export_static_state(model) == {'native': True}
    assert calls == [model]


@pytest.mark.parametrize('tags', [None, [], ['kv_cache'], ['weights']])
def test_latent_wake_resets_padding_after_native_resume(monkeypatch, tags):
    pytest.importorskip("sglang")
    from sglang.srt.managers.scheduler_components import weight_updater
    from isoexec.runtimes.sglang.memory import install_latent_cache_wake_reset
    from isoexec.runtimes.sglang.mla import LatentSGLangBinding
    model = UnifiedModelSGLangWrapper.__new__(UnifiedModelSGLangWrapper)
    torch.nn.Module.__init__(model)
    binding = LatentSGLangBinding()
    cache = torch.ones(16, 576, dtype=torch.bfloat16)
    pointer = cache.data_ptr()
    binding._initialized_latent = {3: pointer}
    binding._pool = SimpleNamespace(get_key_buffer=lambda layer: cache)
    model.attention_binding = binding
    manager = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)))
    calls = []
    def native(self, req):
        calls.append(req)
        cache.fill_(float('nan'))
        return 'native-result'
    cls = weight_updater.SchedulerWeightUpdaterManager
    monkeypatch.setattr(cls, 'resume_memory_occupation', native)
    install_latent_cache_wake_reset()
    installed = cls.resume_memory_occupation
    install_latent_cache_wake_reset()
    assert cls.resume_memory_occupation is installed
    req = SimpleNamespace(tags=tags)
    assert installed(manager, req) == 'native-result'
    assert calls == [req]
    assert cache.data_ptr() == pointer
    if tags == ['weights']:
        assert cache.isnan().all()
    else:
        assert torch.equal(cache, torch.zeros_like(cache))
    assert binding._initialized_latent == {3: pointer}
