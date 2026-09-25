"""Latent cache reset must preserve unrelated buffers and native wake work.

``isoexec.runtimes.vllm.mla`` subclasses the pinned wheel's FlashAttention backend at module scope,
so importing this file needs vLLM. Without the guard below that is a COLLECTION error, and pytest
abandons the whole run before executing anything -- a bare ``pytest isoexec`` returned in six
seconds having proved nothing at all. The skip is the same shape the sibling files use
(``ops/attention/tests/test_varlen_backend_contract_cpu.py``,
``runtimes/vllm/tests/test_registration_cpu.py``) and its reason names the claim that goes unmade,
so ``pytest -rs`` shows a run without the wheel to be a different run.

What is asserted here is correct against the PINNED wheel (``6f573f486``) and is not to be softened
for a newer one: ``post_kv_cache_wake_up`` exists at that commit and was deleted upstream
afterwards, so an ``AttributeError`` from a newer vLLM is a wheel that moved, not a claim that
changed.
"""
import pytest

pytest.importorskip(
    "vllm",
    reason="NOT PROVEN ON THIS HOST: that resetting the MLA latent cache on wake preserves "
           "unrelated buffers and still runs the native wake work. That is a statement about the "
           "pinned vLLM wheel's GPUModelRunner, which is not installed in this environment.",
)

from types import SimpleNamespace  # noqa: E402

import torch  # noqa: E402

from isoexec.runtimes.vllm import mla  # noqa: E402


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
