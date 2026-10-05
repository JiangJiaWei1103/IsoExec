"""V1 controller receipt validation; JSON collaborators do not certify kernels."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import SENTINEL_PREFIX, digest_of
from isoexec.integrations.skyrl.inference import finish_v1_weight_sync
from isoexec.integrations.skyrl.tests.test_logical_extractor_cpu import (
    _extractor,
    extractor_module as extractor_module,
)


def discovery() -> dict[str, list[dict[str, Any]]]:
    return {server: [dict(
        model_api_version=1, gpu_uuid=f"{server}-gpu{rank}",
        process_id=f"{server}-worker{rank}", slot_id=str(rank), expected_rpc_ranks=[0, 1],
        destination={"tp": [rank, 2], "ep": [0, 1]},
        participant={"tp": [rank, 2], "pp": [0, 1], "dp": [0, 1],
                     "ep": [0, 1], "etp": [rank, 2], "cp": [0, 1]},
        native_world={"group_id": server, "rank": rank, "expected_ranks": [0, 1]},
    ) for rank in range(2)] for server in ("engine-a", "engine-b")}


def producers(*, layout="local") -> list[dict[str, Any]]:
    rows = [row for values in discovery().values() for row in values]
    return [dict(model_api_version=1, weight_version="run:1", layout=layout,
                 rank=rank, gpu_uuid=row["gpu_uuid"], destination=row["destination"],
                 source_sha256=(str(rank + 1) if layout == "local" else "a") * 64)
            for rank, row in enumerate(rows)]


class V1Client:
    def __init__(self, *, layout="local"):
        self.server_urls = list(discovery())
        self.events: list[Any] = []
        self.version = 0
        self._isoexec_fleet_update = None
        self.discovery = discovery()
        source = {row["gpu_uuid"]: row for row in producers(layout=layout)}
        self.verified = {server: [dict(row, audited=True, status="ok", phase="VERIFIED",
                                       weight_version="run:1", layout=layout,
                                       source_sha256=source[row["gpu_uuid"]]["source_sha256"],
                                       applied_sha256="b" * 64, updated=2) for row in rows]
                         for server, rows in self.discovery.items()}
        self._isoexec_v1_receipt: dict[str, Any] | None = None

    async def collective_rpc(self, method, kwargs=None):
        self.events.append(method)
        assert method in ("isoexec_weight_sync_destination", "isoexec_verify_after_wake")
        rows = self.discovery if method == "isoexec_weight_sync_destination" else self.verified
        return {server: {"status": 200, "body": {"results": deepcopy(values)}}
                for server, values in rows.items()}

    async def pause_generation(self):
        self.events.append("pause")

    async def resume_generation(self):
        self.events.append("resume")

    async def wake_up(self, tags):
        self.events.append(("wake", tags))

    def increment_weight_version(self):
        assert self._isoexec_v1_receipt is not None  # Controller must verify before advancing its salt.
        self.events.append("salt")
        self.version += 1


@pytest.mark.parametrize("layout", ["local", "full"])
def test_v1_ack_binds_actual_post_wake_workers_and_supports_full_noncolocated_streams(layout):
    client = V1Client(layout=layout)
    source = producers(layout=layout)
    if layout == "full":
        # Full streams can come from a different GPU pool and shard geometry.
        source = [dict(row, gpu_uuid=f"trainer-{row['rank']}", destination={"tp": [0, 1], "ep": [0, 1]})
                  for row in source]
    receipt = asyncio.run(finish_v1_weight_sync(client, [source[:2], source[2:]]))
    assert receipt is client._isoexec_v1_receipt
    assert receipt["model_api_version"] == 1 and receipt["weight_version"] == "run:1"
    assert receipt["verified"] == client.verified
    assert client.events == ["isoexec_weight_sync_destination", "isoexec_verify_after_wake"]
    with pytest.raises(Refusal, match="stale"):
        asyncio.run(finish_v1_weight_sync(client, source))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "stale", "digest", "recipient", "roster", "process", "unaudited"])
def test_v1_ack_refuses_incomplete_or_foreign_readbacks_before_publishing(fault):
    client = V1Client()
    rows = client.verified["engine-b"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "stale":
        rows[-1]["weight_version"] = "run:0"
    elif fault == "digest":
        rows[-1]["source_sha256"] = "c" * 64
    elif fault == "recipient":
        rows[-1]["destination"] = {"tp": [0, 2], "ep": [0, 1]}
    elif fault == "roster":
        client.discovery["engine-b"].pop()
    elif fault == "process":
        rows[-1]["process_id"] = "restarted-worker"
    else:
        rows[-1]["audited"] = False
    with pytest.raises(Refusal):
        asyncio.run(finish_v1_weight_sync(client, producers()))
    assert client._isoexec_v1_receipt is None and client.version == 0


def test_v1_ack_requires_actual_emission_and_rejects_malformed_native_rosters():
    client = V1Client()
    for source in (None, [None], [dict(producers()[0], weight_version=[])], producers() + [producers()[0]]):
        with pytest.raises(Refusal):
            asyncio.run(finish_v1_weight_sync(client, source))
    client.discovery["engine-a"][0]["expected_rpc_ranks"] = [[]]
    with pytest.raises(Refusal, match="native executor"):
        asyncio.run(finish_v1_weight_sync(client, producers()))
    assert client._isoexec_v1_receipt is None


def test_v1_extractor_completion_describes_the_actual_consumed_tensor_stream(extractor_module, monkeypatch):
    extractor, _ = _extractor(extractor_module, monkeypatch, colocated=False)
    # Existing bounded-stream fixture has real tensors and actual extractor
    # methods; only the native CUDA device/UUID accessor is a CPU collaborator.
    monkeypatch.setattr(extractor_module, "torch", SimpleNamespace(
        distributed=SimpleNamespace(is_initialized=lambda: False),
        device=lambda *args: torch.device("cpu"),
        cuda=SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda _: SimpleNamespace(uuid=b"trainer-gpu")),
    ))
    assert extractor.completion_receipt() is None
    chunks = list(extractor.extract_weights(torch.bfloat16))
    actual = [(name, tensor) for chunk in chunks for name, tensor in zip(chunk.names, chunk.tensors)
              if not name.startswith(SENTINEL_PREFIX)]
    receipt = extractor.completion_receipt()
    assert receipt["model_api_version"] == 1 and receipt["gpu_uuid"] == "trainer-gpu"
    assert receipt["source_sha256"] == digest_of(actual)
    assert receipt["weight_version"] == api.handshake(extractor.stage)["weight_version"]
    assert receipt["layout"] == "full" and "source_identity" not in receipt
