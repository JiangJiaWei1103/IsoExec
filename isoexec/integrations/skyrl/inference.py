"""IsoExec-specific control-plane checks over SkyRL's generic worker RPC."""

from collections.abc import Mapping, Iterable
import re
from typing import Any

from isoexec.checks import Refusal
from isoexec.checks.weights import is_newer
from isoexec.sync.participants import ParticipantIdentity, ParticipantManifest


async def reset_prefix_cache_for_weight_update(client, servers: Iterable[str]) -> None:
    """Require authoritative native vLLM reset success on every fleet server.

    The admitted v0.28 dev route consumes query parameters and returns
    {"success": bool}; SkyRL's older JSON-body convenience call is different.
    HTTP 200 alone, an empty body, or a discarded boolean is not a reset proof.
    """
    responses = await client._call_all_servers(
        "/reset_prefix_cache", params={"reset_running_requests": "true"},
    )
    if not isinstance(responses, Mapping) or set(responses) != set(servers):
        raise Refusal("weight_sync.fleet: prefix-cache reset missed a fleet server")
    for server, response in responses.items():
        body = response.get("body") if isinstance(response, Mapping) else None
        if (not isinstance(response, Mapping) or response.get("status") != 200
                or not isinstance(body, Mapping) or body.get("success") is not True):
            raise Refusal(f"weight_sync.fleet: {server}: native prefix-cache reset did not succeed")


async def verify_after_wake(client, tags):
    """Wait for an applied-weight check once both weights and usable KV are awake."""
    # A weights-only wake recreates discarded storage before the new payload arrives.
    # Check after KV restoration (or an ordinary full wake), never against that stale receipt.
    if getattr(client, "_isoexec_fleet_update", None) is not None:
        return  # The fleet transaction verifies after its awaited prefix reset.
    if tags != ["weights"]:
        await client.collective_rpc("isoexec_verify_after_wake")


async def weight_sync_destinations(client):
    """Return live destination reports grouped by their native server URL."""
    results = await client.collective_rpc("isoexec_weight_sync_destination")
    reports = {}
    for server_url in client.server_urls:
        response = results.get(server_url) or {}
        workers = (response.get("body") or {}).get("results")
        if not isinstance(workers, list) or not workers:
            raise RuntimeError(f"weight_sync.destination: missing worker reports from {server_url}")
        reports[server_url] = workers
    return reports


def _v1_producers(values: Any) -> list[Mapping[str, Any]]:
    if isinstance(values, Mapping) and values.get("model_api_version") == 1:
        return [values]
    if isinstance(values, (list, tuple)) and values:
        return [row for value in values for row in _v1_producers(value)]
    raise Refusal("weight_sync.v1: missing actual producer completion receipt")


def _v1_rows(responses: Any, servers: set[str]) -> dict[str, list[Mapping[str, Any]]]:
    if not isinstance(responses, Mapping) or set(responses) != servers:
        raise Refusal("weight_sync.v1: missing or extra native server reply")
    rows = {}
    for server, response in responses.items():
        body = response.get("body") if isinstance(response, Mapping) else None
        result = body.get("results") if isinstance(body, Mapping) else None
        if (not isinstance(response, Mapping) or response.get("status") != 200
                or not isinstance(result, list) or not result
                or any(not isinstance(row, Mapping) or row.get("model_api_version") != 1 for row in result)):
            raise Refusal("weight_sync.v1: missing actual V1 worker receipts")
        rows[server] = result
    return rows


async def finish_v1_weight_sync(client: Any, producer_completions: Any) -> dict[str, Any]:
    """Validate existing V1 post-wake receipts before the caller advances its salt.

    This retains WeightUpdate/EngineSurface and CheckState version ownership;
    it does not use V2 commits or claim a new asynchronous generation fence.
    """
    producers = _v1_producers(producer_completions)
    if any(not isinstance(row.get("weight_version"), str) or not row["weight_version"]
           or row.get("layout") not in ("local", "full") for row in producers):
        raise Refusal("weight_sync.v1: invalid emitted version/layout")
    versions, layouts = {row.get("weight_version") for row in producers}, {row.get("layout") for row in producers}
    if len(versions) != 1 or len(layouts) != 1:
        raise Refusal("weight_sync.v1: producers disagree on version/layout")
    version, layout = next(iter(versions)), next(iter(layouts))
    if not isinstance(version, str) or not version or layout not in ("local", "full"):
        raise Refusal("weight_sync.v1: invalid emitted version/layout")
    previous = getattr(client, "_isoexec_v1_receipt", None)
    if previous is not None and not is_newer(version, previous["weight_version"]):
        raise Refusal("weight_sync.v1: emitted version is stale")
    source_by_gpu, ranks = {}, set()
    for row in producers:
        gpu, digest, rank = row.get("gpu_uuid"), row.get("source_sha256"), row.get("rank")
        if (not isinstance(gpu, str) or not gpu or gpu in source_by_gpu
                or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or type(rank) is not int or rank < 0 or rank in ranks):
            raise Refusal("weight_sync.v1: duplicate or invalid producer identity/digest")
        source_by_gpu[gpu] = row
        ranks.add(rank)
    if layout == "full" and len({row["source_sha256"] for row in producers}) != 1:
        raise Refusal("weight_sync.v1: full producer replicas disagree on emitted bytes")
    servers = set(client.server_urls)
    if not servers or len(servers) != len(client.server_urls):
        raise Refusal("weight_sync.v1: invalid configured server roster")
    discovery = _v1_rows(await client.collective_rpc("isoexec_weight_sync_destination"), servers)
    expected_slots, members, worlds = [], [], {}
    for server, rows in discovery.items():
        roster = rows[0].get("expected_rpc_slots")
        if roster is None:
            ranks = rows[0].get("expected_rpc_ranks")
            if isinstance(ranks, list) and all(type(rank) is int and rank >= 0 for rank in ranks):
                roster = [str(rank) for rank in ranks]
        if (not isinstance(roster, list) or not roster
                or any(not isinstance(rank, str) or not rank for rank in roster)
                or len(roster) != len(set(roster))
                or any((row.get("expected_rpc_slots") if "expected_rpc_slots" in row else
                        [str(rank) for rank in row.get("expected_rpc_ranks", [])]) != roster for row in rows)):
            raise Refusal("weight_sync.v1: invalid native executor slot roster")
        expected_slots.append((server, tuple(str(rank) for rank in roster)))
        for row in rows:
            member = ParticipantIdentity.from_report(server, row)
            members.append(member)
            world = row.get("native_world")
            if not isinstance(world, Mapping):
                raise Refusal("weight_sync.v1: missing native world roster")
            group, rank, roster = world.get("group_id"), world.get("rank"), world.get("expected_ranks")
            if (not isinstance(group, str) or not group or not isinstance(roster, list) or not roster
                    or any(type(value) is not int or value < 0 for value in roster)
                    or len(roster) != len(set(roster)) or type(rank) is not int or rank not in roster):
                raise Refusal("weight_sync.v1: invalid native world membership")
            expected, seen = worlds.setdefault(group, (set(roster), set()))
            if expected != set(roster) or rank in seen:
                raise Refusal("weight_sync.v1: inconsistent or duplicate native world member")
            seen.add(rank)
    manifest = ParticipantManifest(tuple(members), tuple(expected_slots))
    if any(expected != seen for expected, seen in worlds.values()) or len({member.gpu_uuid for member in members}) != len(members):
        raise Refusal("weight_sync.v1: missing or duplicate native physical worker")
    expected = {(member.server, member.slot_id): member for member in manifest.members}
    readbacks = _v1_rows(await client.collective_rpc("isoexec_verify_after_wake"), servers)
    seen = set()
    for server, rows in readbacks.items():
        declared = {row["slot_id"]: row for row in discovery[server]}
        for row in rows:
            member = ParticipantIdentity.from_report(server, row)
            key = server, member.slot_id
            source = source_by_gpu.get(member.gpu_uuid) if layout == "local" else producers[0]
            if (key in seen or expected.get(key) != member or source is None
                    or row.get("destination") != declared.get(member.slot_id, {}).get("destination")
                    or row.get("native_world") != declared.get(member.slot_id, {}).get("native_world")
                    or row.get("expected_rpc_slots") != declared.get(member.slot_id, {}).get("expected_rpc_slots")
                    or row.get("expected_rpc_ranks") != declared.get(member.slot_id, {}).get("expected_rpc_ranks")
                    or (layout == "local" and row.get("destination") != source.get("destination"))
                    or row.get("audited") is not True or row.get("status") != "ok" or row.get("phase") != "VERIFIED"
                    or row.get("weight_version") != version or row.get("layout") != layout
                    or row.get("source_sha256") != source["source_sha256"]
                    or not isinstance(row.get("applied_sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", row["applied_sha256"]) is None
                    or type(row.get("updated")) is not int or row["updated"] <= 0):
                raise Refusal("weight_sync.v1: missing, duplicate, stale or wrong-recipient verified ACK")
            seen.add(key)
    if seen != set(expected):
        raise Refusal("weight_sync.v1: missing verified worker ACK")
    receipt = dict(model_api_version=1, weight_version=version, layout=layout,
                   producers=producers, discovery=discovery, verified=readbacks)
    client._isoexec_v1_receipt = receipt
    return receipt
