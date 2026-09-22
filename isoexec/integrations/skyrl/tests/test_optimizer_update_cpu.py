"""Native SkyRL optimizer completion drains copies before clearing gradient buffers."""

from types import SimpleNamespace

import pytest

pytest.importorskip("skyrl.train.config")
pytest.importorskip("megatron.core")

from isoexec.integrations.skyrl import megatron


def test_completion_check_runs_after_the_native_copy_drain(monkeypatch):
    from isoexec.runtimes.megatron import optimizer_sync

    events = []
    worker = SimpleNamespace(optimizer=object(), actor_module=[object()])
    monkeypatch.setattr(optimizer_sync, "finish_optimizer_step", lambda *args: events.append("drain"))
    megatron.finish_optimizer_step(worker)
    assert events == ["drain"]


@pytest.mark.parametrize("enabled", [False, True])
def test_real_worker_finishes_optimizer_before_grad_buffers_are_cleared(monkeypatch, enabled):
    worker_module = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
    events = []
    worker = SimpleNamespace(
        cfg=SimpleNamespace(enable_isoexec=enabled),
        optimizer=object(),
        model=SimpleNamespace(run_pending_grad_sync=lambda: events.append("finalize")),
        strategy=SimpleNamespace(optimizer_step=lambda *args, **kwargs: events.append("optimizer")),
        scheduler=object(),
        actor_module=[SimpleNamespace(zero_grad_buffer=lambda: events.append("clear"))],
        _micro_batches_accumulated=4,
    )
    monkeypatch.setattr(megatron, "finish_optimizer_step", lambda worker: events.append("finish"))
    assert worker_module.MegatronPolicyWorkerBase.optim_step(worker) is None
    expected = ["finalize", "optimizer", "finish", "clear"]
    assert events == (expected if enabled else ["finalize", "optimizer", "clear"])
    assert worker._micro_batches_accumulated == 0


def test_inference_only_worker_refuses_before_finalize(monkeypatch):
    worker_module = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
    with pytest.raises(RuntimeError, match="no optimizer"):
        worker_module.MegatronPolicyWorkerBase.optim_step(SimpleNamespace(optimizer=None))
