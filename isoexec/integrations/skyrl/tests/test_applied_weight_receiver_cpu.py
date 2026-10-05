"""Production WorkerWrap RPC applies logical tensors and verifies destination bytes."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.handshake import (
    CheckState,
    attach,
    state_of,
)
from isoexec.checks.toolchain import toolchain_fingerprint
from isoexec.checks.topology import Topology
from isoexec.checks.weights import SENTINEL_HANDSHAKE, digest_of, encode_json, sentinels
from isoexec.integrations.skyrl import receiver as receiver_module
from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver as WorkerWrap
from isoexec.schema import Placement


class CoreFixture(nn.Module):
    cfg: Any
    placement: Placement
    shard_plan: dict[str, Any]


class _ParallelConfigFixture:
    world_size = 1
    data_parallel_size = 1


class _VLLMConfigFixture:
    parallel_config = _ParallelConfigFixture()


class _NativeWorkerFixture(WorkerWrap):
    """The native worker owns config; the receiver mixin only reads it."""

    def __init__(self) -> None:
        self._native_config = _VLLMConfigFixture()

    @property
    def vllm_config(self) -> _VLLMConfigFixture:
        return self._native_config


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.core_model = CoreFixture()
        self.core_model.lm = nn.Module()
        self.core_model.lm.a = nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16, device="cpu"))
        self.core_model.lm.b = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16, device="cpu"))
        self.core_model.cfg = SimpleNamespace(tied_head=False)
        self.placement = self.core_model.placement = api.destination(
            api.PlacementSpec(tp=1, ep=1, dp=1, leaves=8, side="engine", etp=1)
        )
        self.core_model.shard_plan = {
            name: SimpleNamespace(ep_local=True) for name, _ in self.core_model.named_parameters()
        }
        self.core_model.mlp = nn.Module()
        self.core_model.mlp.router = nn.Module()
        self.core_model.mlp.router.register_buffer("expert_bias", torch.zeros(2, dtype=torch.float32, device="cpu"))
        attach(
            self,
            CheckState(
                host="vllm",
                config="c",
                execution="e",
                toolchain=toolchain_fingerprint(host="vllm"),
                topology=Topology("vllm", "cpu", 1, 1, 1, 1, 1, 1),
                scoring="contracted",
            ),
        )

    def load_weights(self, pairs):
        return api.load(self.core_model, pairs, strict=False)


@pytest.fixture
def receiver(monkeypatch):
    monkeypatch.setenv("ISOEXEC", "1")
    config = ModuleType("vllm.config")
    monkeypatch.setattr(config, "set_current_vllm_config", lambda _: nullcontext(), raising=False)
    monkeypatch.setitem(sys.modules, "vllm.config", config)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    worker = _NativeWorkerFixture()
    worker.model_runner = SimpleNamespace(model=Wrapper())
    worker.skyrl_get_gpu_uuid = lambda: "cpu-receiver-gpu"
    # Only native identity discovery is a controlled collaborator here; payload
    # copying, coverage, CheckState and post-wake witnesses remain real.
    monkeypatch.setattr(receiver_module, "worker_identity", lambda _, placement: dict(
        process_id="cpu-receiver", slot_id="0",
        participant={axis: [getattr(placement, axis).rank, getattr(placement, axis).size]
                     for axis in ("tp", "pp", "ep", "dp", "etp", "cp")},
        native_world={"group_id": "cpu-receiver-world", "rank": 0, "expected_ranks": [0]},
    ))
    worker.skyrl_start_weight_update(False)
    message = {"handshake": api.handshake(worker.model_runner.model), "weight_version": "receiver:1", "layout": "local"}
    worker._skyrl_load_kernel_weights([(SENTINEL_HANDSHAKE, encode_json(message, device=torch.device("cpu")))])
    return worker


def payload():
    return [
        ("lm.a", torch.arange(6, dtype=torch.bfloat16, device="cpu").view(2, 3)),
        ("lm.b", torch.full((4,), 2, dtype=torch.bfloat16, device="cpu")),
        (
            "mlp.router.expert_bias",
            torch.tensor([0.125, 0.25], dtype=torch.float32, device="cpu"),
        ),
    ]


def send(worker, items):
    worker._skyrl_load_kernel_weights(items)


def finish(worker, items):
    send(worker, sentinels("receiver:1", digest_of(items), device=torch.device("cpu")))
    worker.skyrl_finish_weight_update()


def test_actual_rpc_copies_chunks_and_declared_buffers(receiver):
    items = payload()
    pointers = {n: t.data_ptr() for n, t in receiver.model_runner.model.core_model.named_parameters()}
    send(receiver, items[:1])
    send(receiver, items[1:])
    finish(receiver, items)
    live = dict(receiver.model_runner.model.core_model.named_parameters())
    live.update(receiver.model_runner.model.core_model.named_buffers())
    for name, expected in items:
        assert torch.equal(live[name], expected)
    assert pointers == {n: t.data_ptr() for n, t in receiver.model_runner.model.core_model.named_parameters()}
    assert state_of(receiver.model_runner.model).weight_version == "receiver:1"
    receipt = receiver.isoexec_verify_after_wake()
    assert receipt["model_api_version"] == 1 and receipt["audited"] and receipt["phase"] == "VERIFIED"
    assert receipt["weight_version"] == "receiver:1" and receipt["expected_rpc_ranks"] == [0]
    assert receipt["applied_sha256"] == api.handshake(receiver.model_runner.model)["digests"]["weights"]


@pytest.mark.parametrize("fault", ["drop", "corrupt"])
def test_sender_digest_cannot_certify_a_broken_loader(receiver, fault, monkeypatch):
    model = receiver.model_runner.model
    from isoexec.sync import receiver as shared_receiver

    original = shared_receiver.WeightUpdate._copy

    def broken(update, pairs):
        if fault == "corrupt":
            original(update, pairs)
            with torch.no_grad():
                model.core_model.lm.a.add_(1)

    monkeypatch.setattr(shared_receiver.WeightUpdate, "_copy", broken)
    items = payload()
    send(receiver, items)
    with pytest.raises(Refusal, match="completed stream differs"):
        finish(receiver, items)
    assert state_of(model).weight_version == "0"
    assert receiver._skyrl_weight_update_active


def test_honestly_hashed_partial_stream_is_refused(receiver):
    items = payload()[:1]
    send(receiver, items)
    with pytest.raises(Refusal, match="missing parameters"):
        finish(receiver, items)


@pytest.mark.parametrize("fault", ["name", "dtype", "shape", "duplicate"])
def test_invalid_payload_refuses_before_copy(receiver, fault):
    name, value = payload()[0]
    items = [(name, value)]
    if fault == "name":
        items = [("core_model." + name, value)]
    elif fault == "dtype":
        items = [(name, value.float())]
    elif fault == "shape":
        items = [(name, value.flatten())]
    else:
        items += items
    with pytest.raises(Refusal, match="(weight_sync|digests.weights|received shape/dtype)"):
        send(receiver, items)
    assert torch.count_nonzero(receiver.model_runner.model.core_model.lm.a) == 0


def test_duplicate_across_chunks_and_post_wake_drift_refuse(receiver):
    items = payload()
    send(receiver, items)
    finish(receiver, items)
    with torch.no_grad():
        receiver.model_runner.model.core_model.lm.b.add_(1)
    with pytest.raises(Refusal, match="changed after sync"):
        receiver.isoexec_verify_after_wake()


def test_post_wake_check_requires_completed_sync(receiver):
    with pytest.raises(Refusal, match="completed update"):
        receiver.isoexec_verify_after_wake()


def test_worker_refreshes_decode_caches_once_after_final_wake(receiver, monkeypatch):
    from isoexec.ops import moe

    calls = []
    monkeypatch.setattr(moe, "bump_sync_epoch", lambda: calls.append("refresh"))
    items = payload()
    send(receiver, items)
    finish(receiver, items)
    assert calls == []
    receiver.isoexec_verify_after_wake()
    receiver.isoexec_verify_after_wake()
    assert calls == ["refresh"]


def test_sender_digest_proves_pre_transport_trainer_bytes(receiver):
    items = payload()
    original_digest = digest_of(items)
    items[0][1].view(torch.uint8).flatten()[0] ^= 1
    send(receiver, items)
    send(receiver, sentinels("receiver:1", original_digest, device="cpu"))
    with pytest.raises(Refusal, match="completed stream differs"):
        receiver.skyrl_finish_weight_update()
    assert state_of(receiver.model_runner.model).weight_version == "0"
    assert receiver._skyrl_weight_update_active
