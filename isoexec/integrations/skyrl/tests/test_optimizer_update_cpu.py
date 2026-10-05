"""Normal-import SkyRL seam proof, not native CUDA/Transformer Engine qualification."""

import asyncio
import importlib
import importlib.machinery
import importlib.util
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture(scope="module")
def framework():
    pytest.importorskip("skyrl.train.config")
    before = dict(sys.modules)
    patch = pytest.MonkeyPatch()

    class UnavailableTE:
        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError("CPU seam test cannot execute Transformer Engine")

    try:
        triton_spec = importlib.util.find_spec("triton")
        if triton_spec is not None:
            triton = importlib.import_module("triton")
            if "macos-stub" in getattr(triton, "__version__", ""):
                # The installed macOS import-only placeholder has no runtime;
                # correct Torch's CPU capability probe, never emulate a kernel.
                assert importlib.util.find_spec("triton.runtime") is None
                capability = importlib.import_module("torch.utils._triton")
                original = capability.has_triton_package
                for module in tuple(sys.modules.values()):
                    if module is not None and vars(module).get("has_triton_package") is original:
                        patch.setattr(module, "has_triton_package", lambda: False)
                with patch.context() as unavailable_runtime:
                    unavailable_runtime.setitem(sys.modules, "triton", None)
                    importlib.import_module("torch._dynamo")
                    importlib.import_module("torch._inductor.codecache")
        pytest.importorskip("megatron.core")
        importlib.import_module("megatron.core.extensions.transformer_engine")
        importlib.import_module("megatron.core.models.gpt")
        if importlib.util.find_spec("transformer_engine") is None:
            # Only three unavailable SDK annotation types are supplied. Real
            # SkyRL/MCore/Bridge bodies are normally imported without extraction.
            for name in ("transformer_engine", "transformer_engine.pytorch"):
                sdk = ModuleType(name)
                sdk.__path__ = []
                sdk.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
                setattr(sdk, "__version__", "0.0.0")
                patch.setitem(sys.modules, name, sdk)
            te = sys.modules["transformer_engine.pytorch"]
            setattr(te, "LayerNorm", UnavailableTE)
            setattr(te, "TransformerLayer", UnavailableTE)
            setattr(te, "ops", SimpleNamespace(Sequential=UnavailableTE))
            setattr(sys.modules["transformer_engine"], "pytorch", te)
        worker = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
        integration = importlib.import_module("isoexec.integrations.skyrl.megatron")
        source = Path(worker.__file__).resolve()
        assert source.parts[-2:] == ("megatron", "megatron_worker.py")
        assert Path(worker.MegatronPolicyWorkerBase.optim_step.__code__.co_filename).resolve() == source
        yield worker, integration
    finally:
        patch.undo()
        # Clear imported SDK consumers, so cached HAVE_TE state cannot leak.
        for name in tuple(sys.modules):
            if name not in before and name.startswith(("skyrl.", "megatron.", "torch._dynamo", "torch._inductor",
                                                      "torch._functorch", "isoexec.integrations.skyrl.megatron")):
                module = sys.modules.pop(name)
                parent, _, child = name.rpartition(".")
                package = sys.modules.get(parent)
                if package is not None and getattr(package, child, None) is module:
                    delattr(package, child)


@pytest.mark.parametrize("enabled", [False, True])
def test_real_worker_preserves_nonisoexec_and_v1_paths(framework, monkeypatch, enabled):
    worker_module, integration = framework
    events = []
    worker = SimpleNamespace(
        cfg=SimpleNamespace(enable_isoexec=enabled), optimizer=object(), scheduler=object(),
        model=SimpleNamespace(run_pending_grad_sync=lambda: events.append("finalize")),
        strategy=SimpleNamespace(optimizer_step=lambda *args, **kwargs: events.append("native_step")),
        actor_module=[SimpleNamespace(zero_grad_buffer=lambda: events.append("clear"))],
        _micro_batches_accumulated=4,
    )
    monkeypatch.setattr(integration, "finish_optimizer_step", lambda _worker: events.append("v1_finish"))
    assert worker_module.MegatronPolicyWorkerBase.optim_step(worker) is None
    assert events == (["finalize", "native_step", "v1_finish", "clear"] if enabled
                      else ["finalize", "native_step", "clear"])
    assert worker._micro_batches_accumulated == 0


def test_real_prescore_wrapper_selects_eval_profile_with_native_training_parked(framework, monkeypatch, tmp_path):
    worker_module, _integration = framework
    from isoexec.model.v2.capture import capture
    from isoexec.model.v2.partition import partition
    from isoexec.model.v2.tests.test_capture_cpu import Model
    from isoexec.model.v2.text import text_inputs
    from isoexec.nn import LMHead
    from isoexec.runtimes.megatron.tests.test_v2_cpu import _fixture, _run
    from isoexec.model.v2.sync_state import StageSynchronization
    from isoexec.schema import ShardError

    (host,), inputs = _fixture(tmp_path, monkeypatch, pp=1)
    blueprint = Model().eval()
    blueprint.readout = LMHead(vocab=32, hidden=16)
    examples = text_inputs(blueprint, device="cpu", tokens=4, max_tokens=32, profile="trainer")
    graph = capture(blueprint, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    host.runtime.add_profile(partition(graph, ((0, 2),)).stages[0], training=False)
    host.runtime.install_synchronization(StageSynchronization(
        host.runtime, "prescore-cpu-source", training_validator=host.require_training_resources))
    wrapper = SimpleNamespace(actor_module=[host])
    expected = _run((host,), inputs)
    host._native_training_resident = False
    worker_module.MegatronModelWrapper.eval(wrapper)
    torch.testing.assert_close(_run((host,), inputs), expected, rtol=0, atol=0)
    worker_module.MegatronModelWrapper.train(wrapper)
    with pytest.raises(ShardError, match="gradients/optimizer are offloaded"):
        _run((host,), inputs)


@pytest.mark.parametrize("blocked", [False, True])
def test_real_worker_uses_real_v2_owner_before_writes(framework, monkeypatch, tmp_path, blocked):
    worker_module, integration = framework
    from isoexec.runtimes.megatron import optimizer_sync
    from isoexec.runtimes.megatron.tests.test_v2_cpu import _fixture
    from isoexec.model.v2.sync_state import StageSynchronization, SyncPhase
    from isoexec.schema import ShardError

    (host,), _ = _fixture(tmp_path, monkeypatch, pp=1)
    sync = StageSynchronization(host.runtime, "cpu-seam-source", training_validator=host.require_training_resources)
    host.runtime.install_synchronization(sync)
    for parameter in host.parameters():
        setattr(parameter, "main_param", torch.nn.Parameter(parameter.detach().float()))
    optimizer = SimpleNamespace(optimizer=torch.optim.SGD(
        [getattr(parameter, "main_param") for parameter in host.parameters()], lr=0.01), config=SimpleNamespace())
    events = []
    original_transition = sync.local_update

    @contextmanager
    def transition():
        with original_transition():
            events.append("before")
            assert sync.phase is SyncPhase.UPDATING
            with pytest.raises(RuntimeError):
                host.runtime.require_admission()
            yield

    monkeypatch.setattr(sync, "local_update", transition)
    entry, drain, check = integration.optimizer_step, optimizer_sync._finish_copies, optimizer_sync.copyback_errors

    def traced_entry(worker):
        events.append("isoexec_step")
        return entry(worker)

    def traced_drain(*args):
        events.append("drain")
        return drain(*args)

    def traced_check(*args):
        events.append("after")
        return check(*args)

    def native_step(*args, **kwargs):
        events.append("native_step")
        with torch.no_grad():
            for parameter in host.parameters():
                getattr(parameter, "main_param").add_(0.01)
                parameter.copy_(getattr(parameter, "main_param"))

    monkeypatch.setattr(integration, "optimizer_step", traced_entry)
    monkeypatch.setattr(optimizer_sync, "_finish_copies", traced_drain)
    monkeypatch.setattr(optimizer_sync, "copyback_errors", traced_check)
    if blocked:
        def refuse():
            raise ShardError("blocked owner")
        monkeypatch.setattr(host, "require_execution_ready", refuse)
    worker = SimpleNamespace(
        cfg=SimpleNamespace(enable_isoexec=True), optimizer=optimizer, scheduler=object(),
        model=SimpleNamespace(run_pending_grad_sync=lambda: events.append("finalize")),
        strategy=SimpleNamespace(optimizer_step=native_step),
        actor_module=[SimpleNamespace(module=host, zero_grad_buffer=lambda: events.append("clear"))],
        _micro_batches_accumulated=4,
    )
    if blocked:
        with pytest.raises(ShardError, match="blocked owner"):
            worker_module.MegatronPolicyWorkerBase.optim_step(worker)
        assert events == ["finalize", "isoexec_step"] and worker._micro_batches_accumulated == 4
    else:
        assert worker_module.MegatronPolicyWorkerBase.optim_step(worker) is None
        assert events == ["finalize", "isoexec_step", "before", "native_step", "drain", "after", "clear"]
        assert worker._micro_batches_accumulated == 0
        assert sync.phase is SyncPhase.READY


def test_real_worker_returns_producer_completion_after_sender_and_barrier(framework, monkeypatch):
    worker_module, _ = framework
    events = []
    receipt = {"model_api_version": 2, "weight_version": "proof:1"}

    async def send(*args, **kwargs):
        events.append("send")

    worker = SimpleNamespace(
        _is_lora=False, cfg=SimpleNamespace(placement=SimpleNamespace(colocate_all=False),
                                          fully_async=SimpleNamespace(enabled=False)),
        weight_extractor=SimpleNamespace(defers_prefix_cache_reset=True, completion_receipt=lambda: receipt),
        _weight_transfer_sender=SimpleNamespace(send=send, handles_prefix_cache_reset=False,
                                               force_disable_expandable_segments=False, empty_cache_after_send=False),
        _expandable_segments_disabled_for_sync=lambda **kwargs: nullcontext(),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    result = asyncio.run(worker_module.MegatronPolicyWorkerBase.broadcast_to_inference_engines(
        worker, object(), SimpleNamespace(speculative_config=None, enable_prefix_caching=False, model_dtype="bfloat16")))
    assert result is receipt and events == ["send", "barrier"]


def test_real_inference_only_worker_refuses_before_finalize(framework):
    worker_module, _ = framework
    with pytest.raises(RuntimeError, match="no optimizer"):
        worker_module.MegatronPolicyWorkerBase.optim_step(SimpleNamespace(optimizer=None))
