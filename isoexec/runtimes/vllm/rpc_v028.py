"""Pinned native RPC roster/collection; ordinary vLLM utilities are unchanged."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from functools import wraps
from typing import Any

from isoexec.checks import Refusal

RPC_REPLY_FLAG = "_isoexec_rpc_reply"
WORKER_METHODS = frozenset((
    "isoexec_weight_sync_destination", "isoexec_prepare_weight_update", "isoexec_native_residency_status",
    "isoexec_applied_weight_update", "isoexec_verify_after_wake", "isoexec_commit_weight_update",
    "isoexec_committed_weight_update", "isoexec_abort_weight_update", "skyrl_start_weight_update",
    "skyrl_finish_weight_update", "update_weights_ipc", "update_weights_nccl",
))
CORE_METHODS = frozenset(("isoexec_participant_manifest", "isoexec_publish_weight_version",
                         "isoexec_native_sleep", "isoexec_native_wake"))


def rpc_core_id(parallel: Any) -> str:
    size = parallel.data_parallel_size
    if type(size) is not int or size < 1:
        raise Refusal("vLLM 0.28 RPC identity has an invalid native DP size")
    rank = parallel.data_parallel_index if size > 1 else 0
    if type(rank) is not int or rank not in range(size):
        raise Refusal("vLLM 0.28 RPC identity has an invalid native DP core index")
    return str(rank)


def rpc_slot(parallel: Any, rank: int) -> str:
    world = parallel.world_size
    if type(world) is not int or world < 1 or type(rank) is not int or rank not in range(world):
        raise Refusal("vLLM 0.28 RPC rank is outside the native executor roster")
    scope = rpc_core_id(parallel)
    return str(rank) if parallel.data_parallel_size == 1 else f"dp:{scope}/rpc:{rank}"


def rpc_slots(parallel: Any) -> list[str]:
    return [rpc_slot(parallel, rank) for rank in range(parallel.world_size)]


def worker_kwargs(core: Any, method: object, kwargs: dict | None) -> dict | None:
    if not isinstance(method, str) or method not in WORKER_METHODS:
        return kwargs
    source = ((getattr(core.vllm_config, "additional_config", None) or {}).get("isoexec") or {}).get("model_source") or {}
    if source.get("api_version") != 2:
        return kwargs
    return {**dict(kwargs or {}), RPC_REPLY_FLAG: True}


def worker_call(core: Any, method: str, *, timeout: float | None, kwargs: dict | None = None) -> Any:
    parameters = worker_kwargs(core, method, kwargs)
    if parameters is None:
        return core.model_executor.collective_rpc(method, timeout=timeout)
    return core.model_executor.collective_rpc(method, timeout=timeout, kwargs=parameters)


def worker_refusals(rows: Any) -> tuple[str, ...]:
    """Retain recoverable worker diagnostics after native collection completes."""
    if not isinstance(rows, list):
        return ()  # The endpoint's ordinary schema validation rejects this.
    return tuple(f"slot={row.get('slot_id')} process={row.get('process_id')} "
                 f"{row.get('error_type')}: {row.get('error')}"
                 for row in rows if isinstance(row, Mapping) and row.get("status") == "error")


def _record(value: Any) -> dict[str, Any]:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], Mapping):
        raise Refusal("vLLM 0.28 DP utility requires one authoritative record from each native core")
    return dict(value[0])


def merge_core_replies(method: str, engines: list[bytes], replies: list[Any]) -> list[Any]:
    """Merge only after every independently enumerated native core replied."""
    if len(engines) != len(replies) or not engines or len(set(engines)) != len(engines):
        raise Refusal("vLLM 0.28 native DP utility roster is inconsistent")
    errors = [f"core={engine.hex()} {type(reply).__name__}: {reply}"
              for engine, reply in zip(engines, replies, strict=True) if isinstance(reply, BaseException)]
    if errors:
        raise Refusal("vLLM 0.28 native core RPC refused after all replies: " + "; ".join(errors))
    if method in ("isoexec_participant_manifest", "isoexec_publish_weight_version"):
        records = [_record(reply) for reply in replies]
        scopes = [row.get("rpc_core") for row in records]
        if any(not isinstance(scope, str) or not scope for scope in scopes) or len(set(scopes)) != len(scopes):
            raise Refusal("vLLM 0.28 native DP cores returned missing or duplicate scoped identities")
        roster = [dict(row, transport_core_id=engine.hex()) for engine, row in zip(engines, records, strict=True)]
        if method == "isoexec_publish_weight_version":
            first = records[0]
            fields = ("model_api_version", "status", "source_identity", "weight_version")
            if first.get("status") != "ok" or any(any(row.get(key) != first.get(key) for key in fields) for row in records):
                raise Refusal("vLLM 0.28 native DP cores did not publish the same committed source version")
            return [{**first, "native_cores": roster}]
        slots, workers = [], []
        for row in records:
            if row.get("runtime") != "vllm-0.28" or not isinstance(row.get("expected_rpc_slots"), list) or not isinstance(row.get("workers"), list):
                raise Refusal("vLLM 0.28 native DP core participant declaration is incomplete")
            slots.extend(row["expected_rpc_slots"])
            workers.extend(row["workers"])
        if not slots or len(set(slots)) != len(slots):
            raise Refusal("vLLM 0.28 native DP participant slots overlap")
        return [{"runtime": "vllm-0.28", "expected_rpc_slots": slots, "workers": workers, "native_cores": roster}]
    if any(not isinstance(reply, list) for reply in replies):
        raise Refusal("vLLM 0.28 native worker RPC returned a non-list result")
    rows = [row for reply in replies for row in reply]
    if any(isinstance(row, Mapping) and row.get("status") == "error" for row in rows):
        return rows  # Preserve the original refusal after every rank/core queue was drained.
    if method in ("isoexec_weight_sync_destination", "isoexec_verify_after_wake"):
        slots = []
        for reply in replies:
            if not reply or any(not isinstance(row, Mapping) for row in reply):
                raise Refusal("vLLM 0.28 native DP discovery has no worker replies")
            expected = reply[0].get("expected_rpc_slots")
            if not isinstance(expected, list) or any(row.get("expected_rpc_slots") != expected for row in reply):
                raise Refusal("vLLM 0.28 native DP workers disagree on their core's declared roster")
            slots.extend(expected)
        if not slots or len(set(slots)) != len(slots):
            raise Refusal("vLLM 0.28 native DP discovery slots overlap")
        rows = [dict(row, expected_rpc_slots=list(slots)) for row in rows]
    return rows


def all_dp_utility(original: Any, *, version: str | None = None) -> Any:
    @wraps(original)
    async def collected(client: Any, method: str, *args: Any) -> Any:
        request = args[0] if method == "collective_rpc" and args else None
        if not isinstance(request, str) or request not in WORKER_METHODS | CORE_METHODS:
            return await original(client, method, *args)
        config = getattr(client, "vllm_config", None)
        additional = getattr(config, "additional_config", None)
        if not isinstance(additional, Mapping) or not isinstance(additional.get("isoexec"), Mapping):
            return await original(client, method, *args)
        if version is not None:
            from .residency_v028 import require_version

            require_version(version)
        engines = list(client.core_engines)
        if any(not isinstance(engine, bytes) for engine in engines):
            raise Refusal("vLLM 0.28 native DP engine identities are not byte-addressed")
        replies = await asyncio.gather(
            *(client._call_utility_async(method, *args, engine=engine) for engine in engines),
            return_exceptions=True,
        )
        return merge_core_replies(request, engines, replies)
    setattr(collected, "_isoexec_all_dp_rpc", True)
    return collected
