"""Actual framework sender call paths carry the extractor's declared format."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from skyrl.backends.skyrl_train.weight_sync.weight_extractor import WeightExtractor
from skyrl.backends.skyrl_train.weight_sync.cuda_ipc_strategy import CudaIpcInitInfo, CudaIpcWeightTransferSender
from skyrl.backends.skyrl_train.weight_sync.broadcast_strategy import BroadcastInitInfo, BroadcastWeightTransferSender


@pytest.mark.parametrize("backend", ["ipc", "nccl"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_native_sender_start_uses_extractor_format(monkeypatch, backend, checkpoint: bool):
    events = []
    class Extractor(WeightExtractor):
        @property
        def is_checkpoint_format(self) -> bool:
            return checkpoint
        def extract_weights(self, dtype):
            return iter(())
        def get_weight_metadata(self, dtype):
            return {"names": [], "dtype_names": [], "shapes": []}
    class Client:
        async def start_weight_update(self, **kwargs):
            events.append(("start", kwargs))
        async def finish_weight_update(self, **kwargs):
            events.append(("finish", kwargs))
        async def update_weights_nccl(self, info):
            events.append(("receive", info))
    client: Any = Client()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_args: SimpleNamespace(uuid="GPU-fixture"))
    if backend == "ipc":
        sender = CudaIpcWeightTransferSender(CudaIpcInitInfo(False, "bfloat16"), client)
    else:
        sender = BroadcastWeightTransferSender(BroadcastInitInfo(False, "localhost", 12345, 1, 2), None, client)
        monkeypatch.setattr(sender, "_send_weights", lambda weights: list(weights))
    asyncio.run(sender.send(Extractor(), torch.bfloat16))
    assert events[0] == ("start", {"is_checkpoint_format": checkpoint, "target": "model"})
    assert events[-1] == ("finish", {"target": "model"})
