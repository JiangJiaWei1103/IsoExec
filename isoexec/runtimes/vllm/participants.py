"""vLLM 0.28 participant projection, separate from generic fleet coverage."""

from collections.abc import Mapping, Sequence
import importlib
import os
import socket
from typing import Any

from isoexec.checks import Refusal
from isoexec.sync.participants import ParticipantIdentity, ParticipantManifest
from .rpc_v028 import rpc_core_id, rpc_slot


def worker_identity(worker: Any, placement: Any) -> dict[str, Any]:
    """Read initialized native groups and original executor RPC rank."""
    native = importlib.import_module("vllm.distributed")
    parallel = worker.vllm_config.parallel_config
    if parallel.enable_elastic_ep or parallel.distributed_executor_backend == "external_launcher":
        raise Refusal("vLLM 0.28 participant manifest does not qualify elastic/external-launcher packing")
    for axis in ("tp", "pp", "dp", "ep"):
        expected = getattr(placement, axis)
        if expected.size > 1:
            group = getattr(native, f"get_{axis}_group")()
            if (int(group.world_size), int(group.rank_in_group)) != (
                expected.size,
                expected.rank,
            ) or group.device_group is not expected.group:
                raise Refusal(f"vLLM 0.28 live {axis} group differs from admitted placement")
    for axis in ("pcp", "dcp"):
        if int(getattr(native, f"get_{axis}_group")().world_size) != 1:
            raise Refusal("vLLM V2 participant projection has not qualified native context parallelism")
    world = native.get_world_group()
    ranks = [int(rank) for rank in world.ranks]
    if int(world.world_size) != len(ranks) or int(world.rank) not in ranks:
        raise Refusal("vLLM 0.28 world group has an inconsistent rank roster")
    if not 0 <= worker.rank < parallel.world_size:
        raise Refusal("vLLM 0.28 worker RPC rank differs from executor roster")
    if parallel.nnodes > 1:
        group_id = f"tcp://{parallel.master_addr}:{parallel.master_port}"
    elif parallel.data_parallel_size > 1:
        group_id = f"dp://{parallel.data_parallel_master_ip}:{parallel.data_parallel_master_port}"
    else:
        group_id = str(worker.distributed_init_method)
    return {
        "process_id": f"{socket.gethostname()}:{os.getpid()}",
        "slot_id": rpc_slot(parallel, worker.rank),
        "rpc_core": rpc_core_id(parallel),
        "participant": {
            axis: [int(getattr(placement, axis).rank), int(getattr(placement, axis).size)]
            for axis in ("tp", "pp", "ep", "dp", "etp", "cp")
        },
        "native_world": {"group_id": group_id, "rank": int(world.rank), "expected_ranks": ranks},
    }


def manifest_from_reports(
    declarations: Mapping[str, Any], *, server_urls: Sequence[str], identity: str, engines: int
) -> tuple[ParticipantManifest, dict[str, list[dict[str, Any]]]]:
    """Bind discovery to independent executor and live world rosters.

    The native header owns expected RPC slots; live groups own world membership.
    Neither worker counts nor EP/DP/TP arithmetic reconstruct either roster.
    The framework adapter owns wire decoding, server URLs and engine count.
    """
    if len(server_urls) != len(set(server_urls)) or set(declarations) != set(server_urls):
        raise Refusal("weight_sync.fleet: native manifest missed an expected server")
    expected_slots, members, reports = [], [], {}
    worlds: dict[str, tuple[tuple[int, ...], set[int]]] = {}
    seen_gpus = set()
    for server, declaration in declarations.items():
        if not isinstance(declaration, Mapping) or declaration.get("runtime") != "vllm-0.28":
            raise Refusal("weight_sync.fleet: missing vLLM 0.28 authoritative participant manifest")
        roster, rows = declaration.get("expected_rpc_slots"), declaration.get("workers")
        if roster is None:
            native_ranks = declaration.get("expected_rpc_ranks")
            if isinstance(native_ranks, list) and all(type(rank) is int and rank >= 0 for rank in native_ranks):
                roster = [str(rank) for rank in native_ranks]
        if (
            not isinstance(roster, list)
            or not roster
            or any(not isinstance(rank, str) or not rank for rank in roster)
            or len(roster) != len(set(roster))
            or not isinstance(rows, list)
        ):
            raise Refusal("weight_sync.fleet: invalid native executor rank roster")
        expected_slots.append((server, tuple(roster)))
        reports[server] = rows
        for row in rows:
            if (
                not isinstance(row, Mapping)
                or row.get("source_identity") != identity
                or row.get("model_api_version") != 2
            ):
                raise Refusal("weight_sync.fleet: native participant model/source identity differs")
            member = ParticipantIdentity.from_report(server, row)
            if member.gpu_uuid in seen_gpus:
                raise Refusal("vLLM 0.28 SkyRL deployment requires one physical worker per GPU")
            seen_gpus.add(member.gpu_uuid)
            members.append(member)
            world = row.get("native_world")
            if not isinstance(world, Mapping):
                raise Refusal("weight_sync.fleet: missing native world membership")
            group_id, rank, ranks = world.get("group_id"), world.get("rank"), world.get("expected_ranks")
            if (
                not isinstance(group_id, str)
                or not group_id
                or type(rank) is not int
                or not isinstance(ranks, list)
                or not ranks
                or any(type(value) is not int or value < 0 for value in ranks)
                or len(ranks) != len(set(ranks))
                or rank not in ranks
            ):
                raise Refusal("weight_sync.fleet: invalid native world roster")
            signature = tuple(sorted(ranks))
            expected, observed = worlds.setdefault(group_id, (signature, set()))
            if signature != expected or rank in observed:
                raise Refusal("weight_sync.fleet: inconsistent or duplicate native world rank")
            observed.add(rank)
    if len(worlds) != engines or any(set(expected) != observed for expected, observed in worlds.values()):
        raise Refusal("weight_sync.fleet: missing native engine/world participants")
    return ParticipantManifest(tuple(members), tuple(expected_slots)), reports


__all__ = ["worker_identity", "manifest_from_reports"]
