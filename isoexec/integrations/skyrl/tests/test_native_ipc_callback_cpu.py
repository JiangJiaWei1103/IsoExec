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
