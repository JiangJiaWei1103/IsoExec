"""Real SkyRL dispatch and receipt collection; actor transport alone is stubbed.

Normal imports and actual WorkerDispatch/PPORayActorGroup/PassThroughDispatch
methods exercise the production seam. No Ray actors, CUDA or native transfer
are started, so these tests establish Python routing and result propagation.
"""

import asyncio
from types import SimpleNamespace as NS
from typing import cast

import pytest

pytest.importorskip("skyrl.backends.skyrl_train.workers.worker_dispatch")

from ray.actor import ActorHandle
from skyrl.backends.skyrl_train.distributed.dispatch import ActorInfo, MeshRank
from skyrl.backends.skyrl_train.workers.worker import PPORayActorGroup
from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch
from skyrl.backends.skyrl_train.workers import worker_dispatch as dispatch_module

from isoexec.checks import Refusal
from isoexec.integrations.skyrl.tests.test_fleet_cpu import Client, dispatch, source_receipts
from isoexec.integrations.skyrl.tests.test_v1_ack_cpu import V1Client, producers


def _owner(client, monkeypatch, *, v2=True):
    fixture = dispatch(client, colocated=v2)
    fixture.cfg.trainer = NS(enable_isoexec=True, strategy="megatron", policy=NS(model=NS(lora=NS(rank=0))))
    if not v2:
        fixture.cfg.generator.inference_engine.offload_kv_for_weight_sync = False
    fixture._inference_engine_client = client
    fixture._finish_weight_sync = lambda **kwargs: client.events.append("finish")
    del vars(fixture)["_broadcast_to_inference_engines"]
    producer = source_receipts() if v2 else producers(layout="full")
    calls, resolved, actor_infos = [], [], []
    for rank, value in enumerate(producer):
        def remote(*args, _value=value, **kwargs):
            calls.append((args, kwargs))
            return NS(value=_value)  # Controlled stand-in for one Ray ObjectRef.

        handle = NS(broadcast_to_inference_engines=NS(remote=remote))
        mesh = MeshRank(**value["producer_mesh"]) if v2 else MeshRank(0, 0, rank, 0, 4, 1, 1)
        actor_infos.append(ActorInfo(cast(ActorHandle, handle), mesh))
    group = object.__new__(PPORayActorGroup)
    vars(group)["actor_infos"] = actor_infos
    owner = object.__new__(WorkerDispatch)
    vars(owner).update(vars(fixture), _actor_groups={"policy": group})

    def get(refs):
        result = [ref.value for ref in refs]
        resolved.append(result)
        client.events.append("broadcast")
        return result

    monkeypatch.setattr(dispatch_module.ray, "get", get)
    return owner, producer, calls, resolved


@pytest.mark.parametrize("incomplete_ready", [False, True])
def test_actual_dispatcher_enters_v2_fleet_and_preserves_every_actor_receipt(monkeypatch, incomplete_ready):
    client = Client(bad_ready=incomplete_ready)
    owner, producer, calls, resolved = _owner(client, monkeypatch)
    if incomplete_ready:
        with pytest.raises(Refusal, match="missing physical replica"):
            asyncio.run(owner.save_weights_for_sampler())
        assert "resume" not in client.events and client.version == 0
        assert client.events[-2:] == ["pause", "isoexec_abort_weight_update"]
    else:
        asyncio.run(owner.save_weights_for_sampler())
        assert client.events[-1] == "resume" and client.version == 1
    assert resolved == [producer]
    assert all(actual is emitted for actual, emitted in zip(resolved[0], producer))
    assert len(calls) == len(producer) and all(len(args) == 2 and args[0] is None
                                  and args[1] is owner.cfg.generator.inference_engine
                                  and kwargs == {"model_id": None} for args, kwargs in calls)
    assert "isoexec_prepare_weight_update" in client.events and "isoexec_commit_weight_update" in client.events
    assert client.events.count("prepare") == client.events.count("broadcast") == client.events.count("finish") == 1
    assert client._isoexec_fleet_update is None


@pytest.mark.parametrize("missing_ack", [False, True])
def test_actual_dispatcher_keeps_v1_runtime_and_requires_readback_before_salt(monkeypatch, missing_ack):
    client = V1Client(layout="full")
    if missing_ack:
        client.verified["engine-b"].pop()
    owner, producer, calls, resolved = _owner(client, monkeypatch, v2=False)
    if missing_ack:
        with pytest.raises(Refusal, match="missing verified worker ACK"):
            asyncio.run(owner.save_weights_for_sampler())
        assert client.version == 0 and client._isoexec_v1_receipt is None
    else:
        receipt = asyncio.run(owner.save_weights_for_sampler())
        assert receipt is client._isoexec_v1_receipt and client.version == 1
        assert client.events[-1] == "salt"
    assert resolved == [producer] and len(calls) == 4
    assert client.events[:6] == ["isoexec_weight_sync_destination", "prepare", "pause", "broadcast", "finish", "resume"]
    assert client.events[6:8] == ["isoexec_weight_sync_destination", "isoexec_verify_after_wake"]
    assert client._isoexec_fleet_update is None
