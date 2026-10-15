"""SkyRL waits for worker-local V2 completion without a fleet commit permit."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace as NS
from typing import Any

import pytest

from isoexec.checks import Refusal
from isoexec.integrations.skyrl.fleet import (
    _core_results,
    _names,
    _ready_status,
    _validated_completions,
    _worker_rows,
    save_v2_weights,
)
from isoexec.integrations.skyrl.producers import mesh_identity
from isoexec.sync.participants import ParticipantIdentity
from isoexec.sync.tests.test_fleet_cpu import receipts, reports


def source_receipts(*, layout: str = "full") -> list[dict[str, Any]]:
    declared = [member for rows in reports().values() for member in rows]
    return [
        dict(
            model_api_version=2,
            source_identity="identity",
            weight_version="run:1",
            source_sha256="a" * 64,
            layout=layout,
            rank=rank,
            gpu_uuid=member["gpu_uuid"],
            producer_mesh=dict(
                dp=rank // 4,
                sp=0,
                tp=rank % 2,
                pp=(rank % 4) // 2,
                world_size=len(declared),
                dp_size=2,
                pp_size=2,
            ),
            count=1,
            source_names=["shared"],
        )
        for rank, member in enumerate(declared)
    ]


def producer_roster() -> tuple[tuple[int, ...], ...]:
    return tuple(mesh_identity(source["producer_mesh"]) for source in source_receipts())


def members() -> tuple[ParticipantIdentity, ...]:
    return tuple(
        ParticipantIdentity.from_report(server, row)
        for server, rows in reports().items()
        for row in rows
    )


def test_name_coverage_allows_empty_alias_sets_but_rejects_duplicates():
    assert _names([], "aliases") == frozenset()
    with pytest.raises(Refusal, match="invalid aliases"):
        _names(["same", "same"], "aliases")


def test_native_local_producer_routing_projects_to_worker_stream_identity():
    physical = members()
    sources = source_receipts(layout="local")
    _, version, layout, digests = _validated_completions(
        physical, "identity", sources, producer_roster=producer_roster()
    )
    assert version == "run:1" and layout == "local"
    assert digests == {member.key: "a" * 64 for member in physical}
    ready = {
        server: {
            "status": 200,
            "body": {"results": [dict(row, status="ok", layout="local") for row in rows]},
        }
        for server, rows in receipts("READY").items()
    }
    _ready_status(ready, physical, "identity", sources, version, layout, digests)
    with pytest.raises(Refusal, match="expected native producer"):
        _validated_completions(physical, "identity", sources[:-1], producer_roster=producer_roster())


@pytest.mark.parametrize(
    "fault",
    ["phase", "version", "layout", "source_digest", "applied_digest", "missing_names", "duplicate_names", "participant"],
)
def test_ready_status_rejects_wrong_identity_version_digest_and_coverage(fault):
    physical = members()
    sources, version, layout, digests = _validated_completions(
        physical, "identity", source_receipts(), producer_roster=producer_roster()
    )
    ready = {
        server: {
            "status": 200,
            "body": {"results": [dict(row, status="ok") for row in rows]},
        }
        for server, rows in deepcopy(receipts("READY")).items()
    }
    row = ready["engine-b"]["body"]["results"][-1]
    if fault == "phase":
        row["phase"] = "VERIFIED"
    elif fault == "version":
        row["weight_version"] = "run:0"
    elif fault == "layout":
        row["layout"] = "local"
    elif fault == "source_digest":
        row["source_sha256"] = "c" * 64
    elif fault == "applied_digest":
        row["applied_sha256"] = "not-a-digest"
    elif fault == "missing_names":
        row.pop("applied_held")
    elif fault == "duplicate_names":
        row["received_source"] = ["shared", "shared"]
    else:
        row["participant"] = dict(row["participant"], tp=[99, 100])
    with pytest.raises(Refusal):
        _ready_status(ready, physical, "identity", sources, version, layout, digests)


class Client:
    def __init__(self, *, bad_ready=False, bad_wake=False, bad_prepare=False, stale_executor=False, cancel_verify=False):
        self.events: list[Any] = []
        self.server_urls = list(reports())
        self.version = 0
        self.bad_ready = bad_ready
        self.bad_wake = bad_wake
        self.bad_prepare = bad_prepare
        self.stale_executor = stale_executor
        self.cancel_verify = cancel_verify
        self.sleeping_tags: set[str] = set()
        self.sleep_levels = [1, 2]

    async def collective_rpc(self, method, kwargs=None):
        native = method in ("isoexec_native_sleep", "isoexec_native_wake")
        self.events.append((method, kwargs) if native else method)
        if method == "isoexec_weight_sync_destination":
            return {
                server: {
                    "status": 200,
                    "body": {"results": [dict(row, native_sleep_levels=self.sleep_levels) for row in rows]},
                }
                for server, rows in reports().items()
            }
        if method == "isoexec_participant_manifest":
            return {
                server: {
                    "status": 200,
                    "body": {
                        "results": [
                            {
                                "runtime": "vllm-0.28",
                                "expected_rpc_ranks": [0, 1, 2, 3],
                                "workers": [dict(row, native_sleep_levels=self.sleep_levels) for row in rows],
                            }
                        ]
                    },
                }
                for server, rows in reports().items()
            }
        if method == "isoexec_prepare_weight_update":
            phase = "READY" if self.bad_prepare else "UPDATING"
            return {
                server: {
                    "status": 200,
                    "body": {"results": [dict(row, status="ok", phase=phase) for row in rows]},
                }
                for server, rows in reports().items()
            }
        if native:
            assert kwargs is not None
            if method == "isoexec_native_sleep":
                assert kwargs == {"level": max(self.sleep_levels)}
                self.sleeping_tags = {"weights", "kv_cache"}
            else:
                assert kwargs in ({"tags": ["weights"]}, {"tags": ["kv_cache"]})
                if not self.stale_executor:
                    self.sleeping_tags.difference_update(kwargs["tags"])
            result = {
                server: {
                    "status": 200,
                    "body": {
                        "results": [
                            dict(
                                row,
                                status="ok",
                                executor_sleeping=bool(self.sleeping_tags),
                                sleeping_tags=sorted(self.sleeping_tags),
                            )
                            for row in rows
                        ]
                    },
                }
                for server, rows in reports().items()
            }
            if self.bad_wake and method == "isoexec_native_wake":
                result["engine-b"]["body"]["results"].pop()
            return result
        if method == "isoexec_abort_weight_update":
            return {}
        if method != "isoexec_verify_after_wake":
            raise AssertionError(method)
        assert kwargs == {"complete": True}
        if self.cancel_verify:
            self.cancel_verify = False
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            await asyncio.sleep(0)
        result = {
            server: {
                "status": 200,
                "body": {"results": [dict(row, status="ok") for row in rows]},
            }
            for server, rows in deepcopy(receipts("READY")).items()
        }
        if self.bad_ready:
            result["engine-b"]["body"]["results"].pop()
        return result

    async def pause_generation(self):
        self.events.append("pause")

    async def resume_generation(self):
        self.events.append("resume")

    async def _call_all_servers(self, endpoint, *, params):
        assert endpoint == "/reset_prefix_cache" and params == {"reset_running_requests": "true"}
        self.events.append("reset")
        return {server: {"status": 200, "body": {"success": True}} for server in self.server_urls}

    def increment_weight_version(self):
        self.version += 1


def dispatch(client, *, colocated=True):
    async def prepare(**kwargs):
        client.events.append("prepare")

    def broadcast(*args, **kwargs):
        client.events.append("broadcast")
        return source_receipts()

    engine = NS(
        num_engines=2,
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        expert_parallel_size=1,
        data_parallel_size=1,
        weight_sync_backend="nccl",
        offload_kv_for_weight_sync=not colocated,
    )
    return NS(
        cfg=NS(generator=NS(inference_engine=engine)),
        colocate_all=colocated,
        _actor_groups={"policy": NS(actor_infos=[NS(rank=NS(**source["producer_mesh"])) for source in source_receipts()])},
        _prepare_for_weight_sync=prepare,
        ensure_active_adapter=lambda *args, **kwargs: None,
        _broadcast_to_inference_engines=broadcast,
        _finish_weight_sync=lambda **kwargs: None,
    )


@pytest.mark.parametrize("colocated", [True, False])
def test_skyrl_waits_for_every_local_ready_reply_before_resume(colocated):
    client = Client()
    assert asyncio.run(save_v2_weights(dispatch(client, colocated=colocated), client, None))
    assert client.events == [
        "isoexec_weight_sync_destination",
        "isoexec_participant_manifest",
        "pause",
        "isoexec_prepare_weight_update",
        ("isoexec_native_sleep", {"level": 2}),
        "prepare",
        ("isoexec_native_wake", {"tags": ["weights"]}),
        "broadcast",
        ("isoexec_native_wake", {"tags": ["kv_cache"]}),
        "reset",
        "isoexec_verify_after_wake",
        "resume",
    ]
    assert client.version == 1


@pytest.mark.parametrize("bad_model_id", [False, True])
def test_invalid_declaration_does_not_pause_or_abort_healthy_hosts(bad_model_id):
    client = Client()
    dispatcher = dispatch(client)
    if not bad_model_id:
        dispatcher.cfg.generator.inference_engine.weight_sync_backend = "sharded_rdt"
    with pytest.raises(Refusal, match="main-model native IPC/NCCL"):
        asyncio.run(save_v2_weights(dispatcher, client, "adapter" if bad_model_id else None))
    assert client.events == ["isoexec_weight_sync_destination"] and client.version == 0


@pytest.mark.parametrize("cancelled", [False, True])
def test_failure_aborts_and_never_resumes(cancelled):
    client = Client(bad_ready=not cancelled, cancel_verify=cancelled)
    with pytest.raises(asyncio.CancelledError if cancelled else Refusal):
        asyncio.run(save_v2_weights(dispatch(client), client, None))
    assert "resume" not in client.events and client.version == 0
    assert client.events[-2:] == ["pause", "isoexec_abort_weight_update"]


@pytest.mark.parametrize("body", [{"success": False}, {"success": 1}, {"status": "ok"}, None])
def test_failed_cache_reset_blocks_local_completion_and_resume(monkeypatch, body):
    client = Client()
    original = client._call_all_servers

    async def failed_reset(endpoint, *, params):
        result = await original(endpoint, params=params)
        result["engine-b"]["body"] = body
        return result

    monkeypatch.setattr(client, "_call_all_servers", failed_reset)
    with pytest.raises(Refusal, match="native prefix-cache reset did not succeed"):
        asyncio.run(save_v2_weights(dispatch(client), client, None))
    assert "isoexec_verify_after_wake" not in client.events and "resume" not in client.events


@pytest.mark.parametrize("fault", ["none", "wrong_api", "duplicate", "rank", "missing", "foreign_mesh", "count", "coverage"])
def test_expected_native_producers_are_required_before_ready(fault):
    client = Client()
    owner = dispatch(client)
    values: list[Any] = source_receipts()
    if fault == "none":
        values[-1] = None
    elif fault == "wrong_api":
        values[-1]["model_api_version"] = 1
    elif fault == "duplicate":
        values[-1] = values[0]
    elif fault == "rank":
        values[-1]["rank"] = values[0]["rank"]
    elif fault == "missing":
        values.pop()
    elif fault == "foreign_mesh":
        values[-1]["producer_mesh"]["tp"] = 99
    elif fault == "count":
        values[-1]["count"] = 2
    else:
        for row in values:
            row["source_names"] = ["different"]
    owner._broadcast_to_inference_engines = lambda *args, **kwargs: values
    with pytest.raises(Refusal):
        asyncio.run(save_v2_weights(owner, client, None))
    if fault != "coverage":
        assert "isoexec_verify_after_wake" not in client.events
    assert "resume" not in client.events


@pytest.mark.parametrize("method", ["isoexec_weight_sync_destination", "isoexec_prepare_weight_update", "isoexec_verify_after_wake"])
def test_http_failure_cannot_be_certified_by_a_valid_rpc_body(monkeypatch, method):
    client = Client()
    original = client.collective_rpc

    async def failed_http(actual, kwargs=None):
        response = await original(actual, kwargs)
        if actual == method:
            response["engine-b"]["status"] = 500
        return response

    monkeypatch.setattr(client, "collective_rpc", failed_http)
    with pytest.raises(Refusal, match="collective RPC"):
        asyncio.run(save_v2_weights(dispatch(client), client, None))
    assert "resume" not in client.events and client.version == 0


@pytest.mark.parametrize("levels", [[1], [1, 2]])
def test_provider_sleep_capability_selects_the_request(levels):
    client = Client()
    client.sleep_levels = levels
    assert asyncio.run(save_v2_weights(dispatch(client), client, None))
    assert ("isoexec_native_sleep", {"level": max(levels)}) in client.events


@pytest.mark.parametrize(
    "failure, message",
    [
        ("bad_wake", "lifecycle status missed a physical replica"),
        ("bad_prepare", "must block execution before residency"),
        ("stale_executor", "native isoexec_native_wake did not complete"),
    ],
)
def test_incomplete_lifecycle_aborts_before_transfer(failure, message):
    client = Client(**{failure: True})
    with pytest.raises(Refusal, match=message):
        asyncio.run(save_v2_weights(dispatch(client), client, None))
    assert "broadcast" not in client.events and "resume" not in client.events
    assert client.events[-2:] == ["pause", "isoexec_abort_weight_update"]


def test_core_rpc_records_require_one_mapping_without_guessing_worker_count():
    header = {"runtime": "vllm-0.28", "expected_rpc_ranks": [0, 1], "workers": []}
    assert _core_results({"engine": {"status": 200, "body": {"results": [header]}}}) == {"engine": header}
    for malformed in (header, list(header), [], [header, header], [[header]]):
        with pytest.raises(Refusal, match="one authoritative EngineCore"):
            _core_results({"engine": {"status": 200, "body": {"results": malformed}}})


def test_worker_error_envelope_is_not_success():
    responses = {
        "engine": {
            "status": 200,
            "body": {
                "results": [
                    {"status": "error", "slot_id": "0", "process_id": "p", "error_type": "Refusal", "error": "bad"}
                ]
            },
        }
    }
    with pytest.raises(Refusal, match="native worker refused"):
        _worker_rows(responses)


def test_worker_rows_preserve_the_framework_response_without_normalization():
    rows = [{"model_api_version": 2, "status": "ok", "phase": "READY"}]
    responses = {"engine": {"status": 200, "body": {"results": rows}}}
    decoded = _worker_rows(responses)
    assert decoded == {"engine": rows} and decoded["engine"] is rows
