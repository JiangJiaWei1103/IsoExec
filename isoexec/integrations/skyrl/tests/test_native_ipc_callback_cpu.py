"""The native IPC decoder must route the logical header through the host loader."""
import base64
import contextlib
import pickle
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch


def _rebuild_cpu_buffer(*args):
    assert args[6] == 0
    return torch.arange(4, dtype=torch.uint8)


def test_native_ipc_routes_metadata_to_the_registered_host(monkeypatch):
    module = pytest.importorskip("skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap")
    try:
        import vllm.config  # noqa: F401
    except ModuleNotFoundError:
        vllm = ModuleType("vllm")
        vllm.__path__ = []
        config = ModuleType("vllm.config")
        config.set_current_vllm_config = lambda cfg: contextlib.nullcontext()
        vllm.config = config
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.setitem(sys.modules, "vllm.config", config)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(uuid="gpu-test"))
    monkeypatch.setattr(module, "cuda_uuid_to_str", lambda uuid: uuid)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr("vllm.config.set_current_vllm_config", lambda cfg: contextlib.nullcontext())
    received = []
    worker = SimpleNamespace(_skyrl_weight_update_active=True, _weight_update_active=True, _skyrl_is_checkpoint_format=False,
        weight_transfer_engine=object(), model_runner=SimpleNamespace(model=object()),
        device="cpu", vllm_config=object(), _skyrl_load_kernel_weights=received.extend)
    worker.skyrl_weight_update_target = lambda: (worker.model_runner.model, None)
    request = {"names": ["__isoexec__/handshake"], "shapes": [[4]], "sizes": [4],
        "ipc_handles_pickled": base64.b64encode(pickle.dumps({"gpu-test": (_rebuild_cpu_buffer, [None] * 7)})).decode()}
    module.NewInferenceWorkerWrap.update_weights_ipc(worker, request)
    assert len(received) == 1 and received[0][0] == "__isoexec__/handshake"
    assert torch.equal(received[0][1], torch.arange(4, dtype=torch.uint8))


def test_native_nccl_receive_is_the_frameworks_and_routes_tensors_to_the_registered_host(monkeypatch):
    """I04-a07: IsoExec overrode ``update_weights_nccl`` with a call to
    ``receive_weights(update, load_weights=...)``, a callback vLLM dropped in 0.26, and every engine worker
    raised ``TypeError`` on the first non-colocated payload. The receive is the framework's; the host only
    supplies the loader it dispatches to."""
    module = pytest.importorskip("skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap")
    pytest.importorskip("skyrl.backends.skyrl_train.inference_servers.spec_decode_utils")
    try:
        import vllm.config  # noqa: F401
    except ModuleNotFoundError:
        pytest.skip("the framework's receive path imports vllm.config")

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr("vllm.config.set_current_vllm_config", lambda cfg: contextlib.nullcontext())
    payload = [("__isoexec__/handshake", torch.arange(4, dtype=torch.uint8)), ("lm.head.weight", torch.ones(2, 2))]

    class _Engine:
        """vLLM >= 0.26: no ``load_weights`` parameter; the engine loads through its target model."""

        def __init__(self):
            self.model = None

        def parse_update_info(self, info):
            return info

        def set_weight_update_target(self, model, model_config):
            self.model = model

        def reset_weight_update_target(self):
            self.model = None

        def receive_weights(self, update_info):
            for item in payload:
                self.model.load_weights([item])

    received = []
    worker = SimpleNamespace(_skyrl_weight_update_active=True, weight_transfer_engine=_Engine(),
        model_runner=SimpleNamespace(model=object()), model_config=object(), device="cpu", vllm_config=object(),
        _skyrl_load_kernel_weights=received.extend)
    module.NewInferenceWorkerWrap.update_weights_nccl(worker, {"names": [n for n, _ in payload]})
    assert [name for name, _ in received] == [name for name, _ in payload]
    assert worker.weight_transfer_engine.model is None, "the engine's target is restored after the round"


def test_the_worker_extension_does_not_override_the_frameworks_nccl_receive():
    """Source-level, so it runs without SkyRL or vLLM installed: the extension class body defines no
    ``update_weights_nccl`` (the override that called a vLLM API removed in 0.26)."""
    import ast
    import pathlib

    source = pathlib.Path(__file__).resolve().parents[1] / "vllm.py"
    tree = ast.parse(source.read_text())
    extension = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WorkerExtension")
    defined = {n.name for n in extension.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert "update_weights_nccl" not in defined, defined
    assert [ast.unparse(b) for b in extension.bases] == ["AppliedWeightReceiver", "NewInferenceWorkerWrap"]
