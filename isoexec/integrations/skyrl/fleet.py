"""V2 worker-local completion around SkyRL's weight-sync control flow."""

from __future__ import annotations

from collections.abc import Mapping
import time
import re
from typing import Any

from isoexec.checks import Refusal
from isoexec.sync.participants import ParticipantIdentity, participants

from .inference import reset_prefix_cache_for_weight_update
from isoexec.runtimes.vllm.participants import manifest_from_reports
from isoexec.runtimes.vllm.rpc_v028 import worker_refusals
from .producers import expected_producers, mesh_identity


def _rpc_results(responses: Mapping[str, Any]) -> dict[str, Any]:
    """Decode SkyRL's collective-RPC envelope only at its framework boundary."""
    result = {}
    for server, response in responses.items():
        body = response.get("body") if isinstance(response, Mapping) else None
        if (not isinstance(response, Mapping) or response.get("status") != 200
                or not isinstance(body, Mapping) or "results" not in body):
            raise Refusal(f"weight_sync.fleet: {server}: missing collective RPC results")
        result[server] = body["results"]
    return result


def _worker_rows(responses: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows = _rpc_results(responses)
    if any(not isinstance(values, list) or any(not isinstance(row, dict) for row in values)
           for values in rows.values()):
        raise Refusal("weight_sync.fleet: missing physical worker receipts")
    errors = [f"server={server} {error}" for server, values in rows.items() for error in worker_refusals(values)]
    if errors:
        # Every HTTP/native rank/core reply has been collected before refusal;
        # a following abort cannot consume a successful peer's stale reply.
        raise Refusal("weight_sync.fleet: native worker refused after all replies: " + "; ".join(errors))
    return rows


def _core_results(responses: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Decode one reserved EngineCore record per server, not worker receipts."""
    values = _rpc_results(responses)
    if any(not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], Mapping)
           for rows in values.values()):
        raise Refusal("weight_sync.fleet: expected one authoritative EngineCore RPC record per server")
    records = {server: rows[0] for server, rows in values.items()}
    errors = [f"server={server} {error}" for server, record in records.items()
              for error in worker_refusals(record.get("workers"))]
    if errors:
        raise Refusal("weight_sync.fleet: native manifest refused after all replies: " + "; ".join(errors))
    return records


def _completions(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict) and type(value.get("model_api_version")) is int and value["model_api_version"] == 2:
        return [value]
    if isinstance(value, (list, tuple)) and value:
        return [receipt for item in value for receipt in _completions(item)]
    raise Refusal("weight_sync.fleet: invalid or missing actual V2 producer completion")


def _names(value: Any, field: str) -> frozenset[str]:
    if (not isinstance(value, list)
            or any(not isinstance(name, str) or not name for name in value)
            or len(value) != len(set(value))):
        raise Refusal(f"weight_sync.fleet: invalid {field} name coverage")
    return frozenset(value)


def _validated_completions(members: tuple[ParticipantIdentity, ...], identity: str, values: Any, *,
                           producer_roster: tuple[tuple[int, ...], ...]) -> tuple[list[dict[str, Any]], str, str,
                                                                                 dict[tuple[str, str, str], str]]:
    sources = _completions(values)
    if not sources or any(receipt.get("source_identity") != identity for receipt in sources):
        raise Refusal("weight_sync.fleet: missing actual V2 producer completion receipts")
    meshes = [mesh_identity(receipt.get("producer_mesh")) for receipt in sources]
    ranks = [receipt.get("rank") for receipt in sources]
    gpus = [receipt.get("gpu_uuid") for receipt in sources]
    if (not producer_roster or len(set(producer_roster)) != len(producer_roster)
            or len(meshes) != len(producer_roster) or len(set(meshes)) != len(meshes)
            or set(meshes) != set(producer_roster)
            or any(type(rank) is not int for rank in ranks)
            or set(ranks) != set(range(producer_roster[0][4]))
            or any(not isinstance(gpu, str) or not gpu for gpu in gpus)
            or len(set(gpus)) != len(gpus)):
        raise Refusal("weight_sync.fleet: missing, duplicate or foreign expected native producer")
    for receipt in sources:
        names = receipt.get("source_names")
        digest = receipt.get("source_sha256")
        if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names) or type(receipt.get("count")) is not int
                or receipt["count"] != len(names) or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or not isinstance(receipt.get("weight_version"), str)
                or receipt.get("layout") not in ("local", "full")):
            raise Refusal("weight_sync.fleet: incomplete producer stream/version/digest evidence")
    versions = {receipt.get("weight_version") for receipt in sources}
    layouts = {receipt.get("layout") for receipt in sources}
    if len(versions) != 1 or len(layouts) != 1:
        raise Refusal("weight_sync.fleet: trainers emitted different versions/layouts")
    version, layout = next(iter(versions)), next(iter(layouts))
    if not isinstance(version, str) or not version or layout not in ("local", "full"):
        raise Refusal("weight_sync.fleet: invalid producer version/layout")
    if layout == "full":
        digests = {receipt.get("source_sha256") for receipt in sources}
        if len(digests) != 1:
            raise Refusal("weight_sync.fleet: full producer replicas emitted different logical bytes")
        if any(set(receipt["source_names"]) != set(sources[0]["source_names"]) for receipt in sources):
            raise Refusal("weight_sync.fleet: full producer replicas have different source coverage")
        digest = next(iter(digests))
        if not isinstance(digest, str):
            raise Refusal("weight_sync.fleet: producer has no emitted digest")
        source_digests = {member.key: digest for member in members}
    else:
        gpu_digests = {}
        for receipt in sources:
            gpu = receipt.get("gpu_uuid")
            if not isinstance(gpu, str) or not gpu or gpu in gpu_digests:
                raise Refusal("weight_sync.fleet: duplicate or missing producer GPU identity")
            digest = receipt.get("source_sha256")
            if not isinstance(digest, str):
                raise Refusal("weight_sync.fleet: producer has no emitted digest")
            gpu_digests[gpu] = digest
        # Qualified native IPC pairs each destination with the colocated GPU.
        # The core identifies streams by participants, not this native routing.
        if any(member.gpu_uuid not in gpu_digests for member in members):
            raise Refusal("weight_sync.fleet: missing producer digest for a destination")
        source_digests = {member.key: gpu_digests[member.gpu_uuid] for member in members}
    return sources, version, layout, source_digests


def _source_coverage(values: Any, rows: Mapping[str, list[dict[str, Any]]], *, layout: str) -> None:
    sources = _completions(values)
    by_gpu = {source["gpu_uuid"]: source for source in sources}
    for receipts in rows.values():
        for row in receipts:
            source = sources[0] if layout == "full" else by_gpu.get(row.get("gpu_uuid"))
            required = row.get("required_source")
            if (not isinstance(required, list) or not required
                    or any(not isinstance(name, str) or not name for name in required)
                    or source is None or set(source["source_names"]) != set(required)):
                raise Refusal("weight_sync.fleet: actual producer coverage differs from the native receiver inventory")


def _sleep_level(reports: Mapping[str, list[dict[str, Any]]]) -> int:
    allowed = {1, 2}
    for rows in reports.values():
        for row in rows:
            levels = row.get("native_sleep_levels")
            if (not isinstance(levels, list) or not levels or any(type(level) is not int or level not in (1, 2) for level in levels)
                    or len(set(levels)) != len(levels)):
                raise Refusal("weight_sync.fleet: native provider sleep policy is unavailable")
            allowed.intersection_update(levels)
    if not allowed:
        raise Refusal("weight_sync.fleet: native providers have no common supported sleep request")
    return max(allowed)


def _physical_status(responses: Mapping[str, Any], members: tuple[ParticipantIdentity, ...],
                     identity: str) -> list[dict[str, Any]]:
    expected = {member.key: member for member in members}
    rows = _worker_rows(responses)
    if set(rows) != {member.server for member in members}:
        raise Refusal("weight_sync.fleet: lifecycle status missed an engine server")
    seen, result = set(), []
    for server, statuses in rows.items():
        for row in statuses:
            gpu = row.get("gpu_uuid")
            if not isinstance(gpu, str) or not gpu:
                raise Refusal("weight_sync.fleet: lifecycle worker has no physical GPU identity")
            process = row.get("process_id")
            if not isinstance(process, str) or not process:
                raise Refusal("weight_sync.fleet: lifecycle worker has no process identity")
            key = server, process, gpu
            if key not in expected or key in seen:
                raise Refusal("weight_sync.fleet: duplicate or unknown lifecycle worker")
            if (row.get("status") != "ok" or row.get("model_api_version") != 2 or row.get("source_identity") != identity
                    or row.get("participant") != expected[key].coordinate_dict()
                    or row.get("slot_id") != expected[key].slot_id):
                raise Refusal("weight_sync.fleet: lifecycle identity/topology differs from discovery")
            seen.add(key)
            result.append(row)
    if seen != set(expected):
        raise Refusal("weight_sync.fleet: lifecycle status missed a physical replica")
    return result


async def _native_residency(client: Any, members: tuple[ParticipantIdentity, ...], identity: str,
                            method: str, kwargs: dict[str, Any]) -> None:
    # Executor owns both native worker hooks and sleeping-tag bookkeeping.
    # The reserved RPC retains that owner without EngineCore's scheduler resume.
    responses = await client.collective_rpc(method, kwargs)
    for row in _physical_status(responses, members, identity):
        tags, sleeping = row.get("sleeping_tags"), row.get("executor_sleeping")
        if (not isinstance(tags, list) or any(tag not in ("weights", "kv_cache") for tag in tags)
                or len(tags) != len(set(tags)) or type(sleeping) is not bool or sleeping != bool(tags)):
            raise Refusal("weight_sync.fleet: invalid native executor residency status")
        if method == "isoexec_native_sleep":
            complete = set(tags) == {"weights", "kv_cache"}
        else:
            complete = not set(kwargs["tags"]).intersection(tags)
            if "kv_cache" in kwargs["tags"]:
                complete = complete and not tags and not sleeping
        if not complete:
            raise Refusal(f"weight_sync.fleet: native {method} did not complete on every worker")


def _ready_status(responses: Mapping[str, Any], members: tuple[ParticipantIdentity, ...], identity: str,
                  sources: list[dict[str, Any]], version: str, layout: str,
                  source_digests: Mapping[tuple[str, str, str], str]) -> None:
    rows = _worker_rows(responses)
    _physical_status(responses, members, identity)
    _source_coverage(sources, rows, layout=layout)
    expected = {member.key for member in members}
    seen = set()
    for server, receipts in rows.items():
        for row in receipts:
            process_id, gpu_uuid = row.get("process_id"), row.get("gpu_uuid")
            if not isinstance(process_id, str) or not process_id or not isinstance(gpu_uuid, str) or not gpu_uuid:
                raise Refusal("weight_sync.fleet: local completion has no physical worker identity")
            key = server, process_id, gpu_uuid
            if (key not in expected or key in seen or row.get("phase") != "READY"
                    or row.get("weight_version") != version or row.get("layout") != layout
                    or row.get("source_identity") != identity or row.get("source_sha256") != source_digests.get(key)
                    or not isinstance(row.get("applied_sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", row["applied_sha256"]) is None
                    or _names(row.get("required_source"), "required_source")
                    != _names(row.get("received_source"), "received_source")
                    or _names(row.get("required_held"), "required_held")
                    != _names(row.get("applied_held"), "applied_held")):
                raise Refusal("weight_sync.fleet: local completion identity/version/coverage differs from its producer")
            seen.add(key)
    if seen != expected:
        raise Refusal("weight_sync.fleet: local completion missed a physical replica")


async def save_v2_weights(dispatcher: Any, client: Any, model_id: str | None) -> bool:
    """Return False for V1; let SkyRL wait while each V2 worker becomes ready.

    Failure aborts all replicas and leaves generation paused. The orchestration
    cache-salt counter advances only after the actual source version commits.
    """
    reports = _worker_rows(await client.collective_rpc("isoexec_weight_sync_destination"))
    if set(reports) != set(client.server_urls):
        raise Refusal("weight_sync.fleet: discovery missed an expected native server")
    if not any(row.get("model_api_version") == 2 for rows in reports.values() for row in rows):
        return False
    # Read-only declaration/admission errors must not pause or fail healthy
    # execution owners. The transaction starts only after its complete roster,
    # transport and provider residency policy are known.
    config = dispatcher.cfg.generator.inference_engine
    identity = next(row.get("source_identity") for rows in reports.values() for row in rows
                    if row.get("model_api_version") == 2)
    if not isinstance(identity, str) or not identity:
        raise Refusal("weight_sync.fleet: V2 discovery has no source identity")
    if model_id is not None or config.weight_sync_backend not in ("auto", "cuda_ipc", "nccl", "broadcast"):
        raise Refusal("weight_sync.fleet: V2 requires main-model native IPC/NCCL transport")
    native = await client.collective_rpc("isoexec_participant_manifest")
    manifest, reports = manifest_from_reports(_core_results(native), server_urls=client.server_urls,
                                                identity=identity, engines=config.num_engines)
    members = participants(reports, identity=identity, manifest=manifest)
    producer_roster = expected_producers(dispatcher)
    sleep_level = _sleep_level(reports)
    try:
        await client.pause_generation()
        prepared = await client.collective_rpc("isoexec_prepare_weight_update")
        if any(row.get("phase") != "UPDATING" for row in _physical_status(prepared, members, identity)):
            raise Refusal("weight_sync.fleet: every physical replica must block execution before residency changes")
        offload_kv = not dispatcher.colocate_all and config.offload_kv_for_weight_sync
        if dispatcher.colocate_all or offload_kv:
            # Native is_sleeping also reports a paused scheduler. Sleep through
            # the residency owner before SkyRL considers trainer GPU onload.
            await _native_residency(client, members, identity, "isoexec_native_sleep", {"level": sleep_level})
        await dispatcher._prepare_for_weight_sync(adapter_only_sync=False)
        dispatcher.ensure_active_adapter("policy", model_id, require_model_resident=True)
        if dispatcher.colocate_all or offload_kv:
            await _native_residency(client, members, identity, "isoexec_native_wake", {"tags": ["weights"]})
        started = time.perf_counter()
        values = dispatcher._broadcast_to_inference_engines(client, model_id=model_id)
        dispatcher._finish_weight_sync(adapter_only_sync=False)
        dispatcher.last_weight_sync_seconds = time.perf_counter() - started
        sources, version, layout, source_digests = _validated_completions(
            members, identity, values, producer_roster=producer_roster,
        )
        if dispatcher.colocate_all or offload_kv:
            await _native_residency(client, members, identity, "isoexec_native_wake", {"tags": ["kv_cache"]})
        await reset_prefix_cache_for_weight_update(client, reports)
        verified = await client.collective_rpc("isoexec_verify_after_wake", {"complete": True})
        _ready_status(verified, members, identity, sources, version, layout, source_digests)
        await client.resume_generation()
        client.increment_weight_version()
        return True
    except BaseException as error:
        try:
            await client.pause_generation()
        except BaseException as pause_error:
            error.add_note(f"Fleet pause also failed: {pause_error}")
        try:
            await client.collective_rpc("isoexec_abort_weight_update", {"reason": str(error)})
        except BaseException as abort_error:
            error.add_note(f"Fleet abort also failed: {abort_error}")
        raise


__all__ = ["save_v2_weights"]
