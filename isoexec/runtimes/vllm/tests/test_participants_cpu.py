"""Independent native roster declarations are not reconstructed from replies."""

from copy import deepcopy
import importlib
from types import SimpleNamespace as NS

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.vllm.participants import manifest_from_reports, worker_identity
from isoexec.schema import Axis
from isoexec.sync.tests.test_fleet_cpu import reports


def _responses():
    return {server: {"runtime": "vllm-0.28", "expected_rpc_ranks": [0, 1, 2, 3],
                                           "workers": rows} for server, rows in reports().items()}


def test_native_expected_slots_reject_an_incomplete_reply_instead_of_censusing_it_as_complete():
    values = _responses()
    manifest, _ = manifest_from_reports(values, server_urls=["engine-a", "engine-b"], identity="identity", engines=2)
    assert len(manifest.members) == 8
    incomplete = deepcopy(values)
    incomplete["engine-b"]["workers"].pop()
    with pytest.raises(Refusal, match="missing native engine/world|expected runtime slot"):
        manifest_from_reports(incomplete, server_urls=["engine-a", "engine-b"], identity="identity", engines=2)
    with pytest.raises(Refusal, match="expected server"):
        manifest_from_reports({"engine-a": values["engine-a"]}, server_urls=["engine-a", "engine-b"],
                                identity="identity", engines=2)


def test_live_world_roster_detects_an_omitted_dp_server_without_server_packing_arithmetic():
    # Both servers belong to the same declared native world. Even an incomplete
    # client URL list cannot make half that world's independent roster complete.
    values = _responses()
    for server, offset in (("engine-a", 0), ("engine-b", 4)):
        for index, row in enumerate(values[server]["workers"]):
            row["native_world"] = {"group_id": "native-world", "rank": offset + index, "expected_ranks": list(range(8))}
    manifest, _ = manifest_from_reports(values, server_urls=["engine-a", "engine-b"], identity="identity", engines=1)
    assert len(manifest.members) == 8
    with pytest.raises(Refusal, match="missing native engine/world"):
        manifest_from_reports({"engine-a": values["engine-a"]}, server_urls=["engine-a"], identity="identity", engines=1)


def test_native_worker_projection_uses_live_groups_and_keeps_context_parallelism_unqualified(monkeypatch):
    group, context = NS(world_size=2, rank_in_group=1, device_group=object()), NS(world_size=1)
    native = NS(get_tp_group=lambda: group, get_pcp_group=lambda: context, get_dcp_group=lambda: context,
                get_world_group=lambda: NS(world_size=2, rank=1, ranks=[0, 1]))
    original = importlib.import_module
    monkeypatch.setattr("isoexec.runtimes.vllm.participants.importlib.import_module",
                        lambda name: native if name == "vllm.distributed" else original(name))
    one, tp = Axis(1, 0, None), Axis(2, 1, group.device_group)
    placement = NS(tp=tp, pp=one, ep=one, dp=one, etp=tp, cp=one)
    worker = NS(rank=1, distributed_init_method="tcp://fixture:1",
                vllm_config=NS(parallel_config=NS(enable_elastic_ep=False, distributed_executor_backend="mp",
                                                 world_size=2, nnodes=1, data_parallel_size=1)))
    identity = worker_identity(worker, placement)
    assert identity["slot_id"] == "1" and identity["participant"]["etp"] == [1, 2]
    assert identity["native_world"] == {"group_id": "tcp://fixture:1", "rank": 1, "expected_ranks": [0, 1]}
    context.world_size = 2
    with pytest.raises(Refusal, match="not qualified native context"):
        worker_identity(worker, placement)
