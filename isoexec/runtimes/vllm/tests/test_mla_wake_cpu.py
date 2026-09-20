"""Latent cache reset must preserve unrelated buffers and native wake work."""
from types import SimpleNamespace
import torch

from isoexec.runtimes.vllm import mla


def _model():
    model = torch.nn.Module()
    model.attention = torch.nn.Module()
    impl = object.__new__(mla.MLAImpl)
    impl._cache = torch.full((2, 16, 576), float('nan'))
    impl._initialized_cache = None
    model.attention.impl = impl
    model.register_buffer('ordinary', torch.ones(3))
    return model, impl


def test_reset_clears_latent_padding_preserves_storage_and_other_buffers():
    model, impl = _model()
    pointer = impl._cache.data_ptr()
    assert mla.reset_latent_caches(model) == 1
    assert torch.count_nonzero(impl._cache) == 0
    assert impl._initialized_cache == pointer == impl._cache.data_ptr()
    assert torch.equal(model.ordinary, torch.ones(3))


def test_kv_wake_hook_calls_native_first_and_installs_once(monkeypatch):
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker
    model, impl = _model()
    calls = []

    def native(runner):
        assert torch.isnan(impl._cache).all()
        calls.append(runner)
        return 'native-result'

    monkeypatch.setattr(GPUModelRunner, 'post_kv_cache_wake_up', native)
    # Keep the process-global companion sleep wrapper isolated to this test.
    monkeypatch.setattr(Worker, 'sleep', Worker.sleep)
    mla.install_kv_wake_reset()
    installed = GPUModelRunner.post_kv_cache_wake_up
    mla.install_kv_wake_reset()
    assert GPUModelRunner.post_kv_cache_wake_up is installed
    runner = SimpleNamespace(model=model)
    assert installed(runner) == 'native-result'
    assert calls == [runner]
    assert torch.count_nonzero(impl._cache) == 0


def test_mla_refuses_unqualified_sleep_level_without_touching_dense_worker(monkeypatch):
    import pytest
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker
    monkeypatch.setattr(GPUModelRunner, 'post_kv_cache_wake_up', lambda runner: None)
    monkeypatch.setattr(Worker, 'sleep', lambda worker, level=1: level)
    mla.install_kv_wake_reset()
    model, _ = _model()
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    assert Worker.sleep(worker, 1) == 1
    with pytest.raises(RuntimeError, match='only level-1'):
        Worker.sleep(worker, 2)
    worker.model_runner.model = torch.nn.Module()
    assert Worker.sleep(worker, 2) == 2


def test_direct_expert_materialization_preserves_full_logical_weight_updates():
    from isoexec.common import build_unified_model, MoE
    from isoexec.common.reference import reference_table
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.runtimes.parallel import shard, trivial_placement
    from isoexec.ops.moe_sm90 import packed_experts

    cfg = tiny_configs()['tiny_moe']
    model = build_unified_model(cfg, reference_table())
    expected_shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    shard(model, trivial_placement(side='engine'), device='cpu', pack_experts_at_allocation=True)
    assert {name: tuple(p.shape) for name, p in model.named_parameters()} == expected_shapes
    layers = [module for module in model.modules() if isinstance(module, MoE)]
    original_buffers = [packed_experts.packed_expert_weights(layer) for layer in layers]
    pointers = [[buffer.data_ptr() for buffer in pair] for pair in original_buffers]
    for generation in (1, 2):
        state = {name: torch.full_like(parameter, generation * .125)
                 for name, parameter in model.named_parameters()}
        result = model.load_state_dict(state, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        assert all(torch.equal(parameter, state[name]) for name, parameter in model.named_parameters())
        for layer, original_pointers in zip(layers, pointers):
            pair = packed_experts.packed_expert_weights(layer)
            assert [buffer.data_ptr() for buffer in pair] == original_pointers
            assert torch.equal(pair[0], torch.stack([torch.cat((e.gate, e.up)) for e in layer.held_experts()]))
            assert torch.equal(pair[1], torch.stack([e.down for e in layer.held_experts()]))
