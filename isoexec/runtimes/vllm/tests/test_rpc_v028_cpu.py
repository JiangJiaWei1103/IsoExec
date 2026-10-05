"""Native RPC collection controls; partial owners/queues do not qualify GPU execution."""

import asyncio
from collections import deque
from types import MethodType, SimpleNamespace as NS
from typing import Any

import pytest

from isoexec.checks import Refusal
from isoexec.integrations.skyrl.fleet import _worker_rows
from isoexec.integrations.skyrl.fleet import _core_results
from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver, v2_rpc_reply
from isoexec.runtimes.vllm.residency_v028 import owner_collective_rpc, participant_manifest
from isoexec.runtimes.vllm.rpc_v028 import all_dp_utility, rpc_slot


class Probe(AppliedWeightReceiver):
    def __init__(self, core: int, rank: int, *, fail: bool = False) -> None:
        self.rank, self.fail, self.marker = rank, fail, f'{core}:{rank}:first'
        self.vllm_config = NS(additional_config={'isoexec': {'model_source': {'api_version': 2}}},
                             parallel_config=NS(world_size=2, data_parallel_size=2, data_parallel_index=core))

    @v2_rpc_reply
    def isoexec_native_residency_status(self):
        if self.fail:
            raise Refusal('controlled native worker admission failure')
        return {'marker': self.marker}


def test_rpc_envelope_preserves_direct_exceptions_and_never_needs_model_ready_state():
    worker = Probe(1, 0, fail=True)
    with pytest.raises(Refusal, match='controlled native worker'):
        worker.isoexec_native_residency_status()
    # Native dispatch adds the private opt-in outside the direct API signature.
    reply = getattr(worker, 'isoexec_native_residency_status')(_isoexec_rpc_reply=True)
    assert reply['status'] == 'error' and reply['error_type'] == 'isoexec.checks.Refusal'
    assert reply['error'] == 'controlled native worker admission failure'
    assert reply['slot_id'] == 'dp:1/rpc:0' and reply['process_id']
    assert 'identity_error_type' not in reply  # No model exists or advertises READY.


def test_native_dp_manifest_merges_explicit_core_rosters_without_rank_arithmetic():
    async def original(*_args):
        raise AssertionError('IsoExec must not use native engine-zero-only aggregation')
    cores = []
    for index in (1, 0):  # Actual owner order need not be DP-major.
        config = NS(world_size=2, data_parallel_size=2, data_parallel_index=index)
        rows = [dict(slot_id=rpc_slot(config, rank)) for rank in (0, 1)]
        executor = NS(collective_rpc=lambda _method, timeout=None, rows=rows: rows)
        cores.append(NS(model_executor=executor, vllm_config=NS(parallel_config=config, additional_config={})))
    client = NS(core_engines=[b'opaque-second', b'opaque-first'],
                vllm_config=NS(additional_config={'isoexec': {}}))
    async def call(method, request, *_args, engine):
        assert method == 'collective_rpc' and request == 'isoexec_participant_manifest'
        return [participant_manifest(cores[client.core_engines.index(engine)], timeout=None)]
    client._call_utility_async = call
    result = asyncio.run(all_dp_utility(original)(client, 'collective_rpc', 'isoexec_participant_manifest'))
    assert result[0]['expected_rpc_slots'] == ['dp:1/rpc:0', 'dp:1/rpc:1', 'dp:0/rpc:0', 'dp:0/rpc:1']
    assert len(result[0]['workers']) == 4 and len(result[0]['native_cores']) == 2
    # A worker can refuse between successful initial discovery and manifest.
    # Preserve its original diagnostic after both authoritative cores replied.
    result[0]['workers'][0] = {'status': 'error', 'slot_id': 'dp:1/rpc:0', 'process_id': 'host:1',
                               'error_type': 'isoexec.schema.run.ShardError', 'error': 'controlled placement refusal'}
    with pytest.raises(Refusal, match='ShardError: controlled placement refusal'):
        _core_results({'server': {'status': 200, 'body': {'results': result}}})
    ordinary_calls = []
    async def ordinary(_client, method, *args):
        ordinary_calls.append((method, args))
        return ['ordinary-native-result']
    del client.vllm_config
    result = asyncio.run(all_dp_utility(ordinary)(client, 'collective_rpc', 'update_weights_nccl'))
    assert result == ['ordinary-native-result'] and ordinary_calls == [('collective_rpc', ('update_weights_nccl',))]


def test_actual_native_collectors_drain_mixed_worker_refusals_all_dp_cores_and_next_rpc(monkeypatch):
    """Mandatory SDK ABI selector: actual collector methods, controlled CPU queues."""
    native = pytest.importorskip('vllm.v1.executor.multiproc_executor')
    engine = pytest.importorskip('vllm.v1.engine.core')
    clients = pytest.importorskip('vllm.v1.engine.core_client')
    workers, queues, cores = [], [], []

    class ResponseQueue:
        def __init__(self):
            self.entries: deque = deque()
        def dequeue(self, *, timeout):
            return self.entries.popleft()

    for index in range(2):
        cohort = [Probe(index, rank, fail=index == rank == 0) for rank in range(2)]
        workers.extend(cohort)
        replies = [ResponseQueue(), ResponseQueue()]
        queues.extend(replies)
        def broadcast(message, cohort=cohort, replies=replies):
            method, args, kwargs, _rank = message
            for worker, queue in zip(cohort, replies, strict=True):
                result = getattr(worker, method)(*args, **kwargs)
                queue.entries.append((native.WorkerProc.ResponseStatus.SUCCESS, result))
        owner = native.MultiprocExecutor.__new__(native.MultiprocExecutor)
        owner.is_failed = False
        owner.rpc_broadcast_mq = NS(enqueue=broadcast)
        owner.response_mqs, owner.futures_queue = replies, deque()
        cores.append(NS(model_executor=owner, vllm_config=cohort[0].vllm_config))
    real_core_call = owner_collective_rpc(engine.EngineCore.collective_rpc, version='0.28.0')
    client = clients.DPLBAsyncMPClient.__new__(clients.DPLBAsyncMPClient)
    client.vllm_config = cores[0].vllm_config
    client.core_engines = [b'first-core', b'second-core']
    completed = []
    async def transport(method, *args, engine):
        index = client.core_engines.index(engine)
        if index:
            await asyncio.sleep(0.01)
        result = real_core_call(cores[index], *args)
        completed.append(index)
        return result
    client._call_utility_async = transport
    client.call_utility_async = MethodType(all_dp_utility(clients.DPLBAsyncMPClient.call_utility_async,
                                                        version='0.28.0'), client)
    result = asyncio.run(client.collective_rpc_async('isoexec_native_residency_status'))
    assert len(result) == 4 and completed == [0, 1] and all(not queue.entries for queue in queues)
    with pytest.raises(Refusal, match='controlled native worker admission failure'):
        _worker_rows({'server': {'status': 200, 'body': {'results': result}}})
    for worker in workers:
        worker.fail = False
        worker.marker = worker.marker.replace('first', 'second')
    completed.clear()
    result = asyncio.run(client.collective_rpc_async('isoexec_native_residency_status'))
    assert {row['marker'] for row in result} == {'0:0:second', '0:1:second', '1:0:second', '1:1:second'}
    assert completed == [0, 1] and all(not queue.entries for queue in queues)
