"""Normal-import SkyRL seam proof, not native CUDA/Transformer Engine qualification."""

import importlib
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(scope="module")
def framework(request):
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
        pytest.importorskip("triton.runtime")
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
        module_name = getattr(request, "param", "skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
        worker = pytest.importorskip(module_name)
        integration = importlib.import_module("isoexec.integrations.skyrl.megatron")
        source = Path(worker.__file__).resolve()
        assert source.parts[-2:] == ("megatron", module_name.rsplit(".", 1)[1] + ".py")
        if module_name.endswith("megatron_worker"):
            assert Path(worker.MegatronPolicyWorkerBase.optim_step.__code__.co_filename).resolve() == source
        yield worker, integration
    finally:
        patch.undo()
        # Clear SDK consumers so annotation-only HAVE_TE state cannot leak.
        # Torch's AOT/Inductor modules register process-global cache artifacts;
        # deleting and reimporting them can register the same artifact twice.
        # Keep those modules alive for subsequent capture tests in this process.
        for name in tuple(sys.modules):
            if name not in before and name.startswith(("skyrl.", "megatron.", "isoexec.integrations.skyrl.megatron")):
                module = sys.modules.pop(name)
                parent, _, child = name.rpartition(".")
                package = sys.modules.get(parent)
                if package is not None and getattr(package, child, None) is module:
                    delattr(package, child)


@pytest.mark.parametrize("enabled", [False, True])
def test_real_worker_preserves_nonisoexec_and_isoexec_paths(framework, monkeypatch, enabled):
    worker_module, integration = framework
    events = []
    worker = SimpleNamespace(
        cfg=SimpleNamespace(), enable_isoexec=enabled, isoexec_model=None, optimizer=object(), scheduler=object(),
        model=SimpleNamespace(run_pending_grad_sync=lambda: events.append("finalize")),
        strategy=SimpleNamespace(optimizer_step=lambda *args, **kwargs: events.append("native_step")),
        actor_module=[SimpleNamespace(zero_grad_buffer=lambda: events.append("clear"))],
        _micro_batches_accumulated=4,
    )
    monkeypatch.setattr(integration, "finish_optimizer_step", lambda _worker: events.append("isoexec_finish"))
    assert worker_module.MegatronPolicyWorkerBase.optim_step(worker) is None
    assert events == (["finalize", "native_step", "isoexec_finish", "clear"] if enabled
                      else ["finalize", "native_step", "clear"])
    assert worker._micro_batches_accumulated == 0


def test_real_inference_only_worker_refuses_before_finalize(framework):
    worker_module, _ = framework
    with pytest.raises(RuntimeError, match="no optimizer"):
        worker_module.MegatronPolicyWorkerBase.optim_step(SimpleNamespace(optimizer=None))
