"""The explicitly admitted vLLM 0.28.0 EngineCore/Executor residency contract."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from importlib import import_module
import re
from typing import Any, cast

from isoexec.checks import Refusal
from isoexec.runtimes.residency import NativeResidencyOwner, ResidencyStatus, update_residency
from .rpc_v028 import RPC_REPLY_FLAG, all_dp_utility, rpc_core_id, rpc_slots, worker_call, worker_kwargs, worker_refusals


def require_version(version: object) -> None:
    # Local build identifiers retain the release contract. Unqualified nightly,
    # patch and minor versions require their own explicit native adapter.
    if not isinstance(version, str) or re.fullmatch(r"0\.28\.0(?:\+[A-Za-z0-9._-]+)?", version) is None:
        raise Refusal(f"V2 native residency requires the vLLM 0.28.0 contract, got {version!r}")


class VLLM028ResidencyOwner:
    """Translate native fields only here; policy never inspects an executor."""

    managed_resources = frozenset(("weights", "kv_cache"))

    def __init__(self, core: Any) -> None:
        self.core = core
        self.executor = core.model_executor

    def require_paused(self) -> None:
        settings = (self.core.vllm_config.additional_config or {}).get("isoexec") or {}
        source = settings.get("model_source") or {}
        if source.get("api_version") != 2 or not self.core.is_scheduler_paused():
            raise Refusal("V2 native residency requires an explicitly selected model and paused scheduler")

    def residency(self) -> ResidencyStatus:
        sleeping, resources = self.executor.is_sleeping, self.executor.sleeping_tags
        if (
            type(sleeping) is not bool
            or not isinstance(resources, set)
            or not resources <= self.managed_resources
            or sleeping != bool(resources)
        ):
            raise Refusal("vLLM 0.28 native executor residency bookkeeping is inconsistent")
        return ResidencyStatus(sleeping, frozenset(resources))

    def sleep(self, request: object) -> None:
        self.executor.sleep(level=cast(int, request))

    def wake(self, resources: Sequence[str] | None) -> None:
        self.executor.wake_up(tags=None if resources is None else list(resources))

    def status(self, *, timeout: float | None) -> list[dict[str, Any]]:
        rows = worker_call(self.core, "isoexec_native_residency_status", timeout=timeout)
        current = self.residency()
        return [dict(row, executor_sleeping=current.sleeping, sleeping_tags=sorted(current.resources)) for row in rows]


def participant_manifest(core: Any, *, timeout: float | None) -> dict[str, Any]:
    """Declare RPC slots independently of worker discovery result coverage."""
    world = core.vllm_config.parallel_config.world_size
    if type(world) is not int or world < 1:
        raise Refusal("vLLM 0.28 participant discovery requires its native parallel world size")
    workers = worker_call(core, "isoexec_weight_sync_destination", timeout=timeout)
    return {"runtime": "vllm-0.28", "expected_rpc_ranks": list(range(world)),
            "expected_rpc_slots": rpc_slots(core.vllm_config.parallel_config),
            "rpc_core": rpc_core_id(core.vllm_config.parallel_config), "workers": workers}


def _record_ready_weight_version(core: Any, rows: Any) -> None:
    """Advance one EngineCore after every local worker completed the update."""
    owner = VLLM028ResidencyOwner(core)
    errors = worker_refusals(rows)
    if errors:
        raise Refusal("V2 local completion refused after all worker replies: " + "; ".join(errors))
    world = core.vllm_config.parallel_config.world_size
    records = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    versions = {row.get("weight_version") for row in records}
    identities = {row.get("source_identity") for row in records}
    if (not isinstance(rows, list) or len(rows) != world
            or len(records) != world or len(versions) != 1 or len(identities) != 1
            or {row.get("slot_id") for row in records} != set(rpc_slots(core.vllm_config.parallel_config))
            or len({row.get("gpu_uuid") for row in records}) != world
            or any(not isinstance(row, dict) or row.get("phase") != "READY" or row.get("status") != "ok"
                   or row.get("model_api_version") != 2 or not isinstance(row.get("gpu_uuid"), str) or not row["gpu_uuid"]
                   or not isinstance(row.get("source_identity"), str) or not row["source_identity"]
                   or not isinstance(row.get("weight_version"), str) or not row["weight_version"]
                   for row in rows)):
        raise Refusal("V2 local completion requires every native worker READY on one source version")
    version = next(iter(versions))
    if not isinstance(version, str):
        raise Refusal("V2 local completion has no weight version")
    if core.get_weight_version() == version:
        return
    owner.require_paused()
    core.set_weight_version(version)
    if core.get_weight_version() != version:
        raise Refusal("V2 native completed weight version readback differs")


def owner_collective_rpc(
    original: Any,
    *,
    owner_factory: Callable[[Any], NativeResidencyOwner] = VLLM028ResidencyOwner,
    version: str | None = None,
) -> Any:
    """Wrap this version's native method without changing ordinary V1 RPCs.

    Explicit construction without a package version supports native-free ABI
    fixtures. Production install always supplies the imported package version.
    """

    @wraps(original)
    def controlled(
        core: Any, method: Any, timeout: float | None = None, args: tuple = (), kwargs: dict | None = None
    ) -> Any:
        if method not in ("isoexec_native_sleep", "isoexec_native_wake", "isoexec_participant_manifest"):
            if method == "isoexec_verify_after_wake" and args:
                raise Refusal("V2 post-wake RPC accepts named arguments only")
            parameters = worker_kwargs(core, method, kwargs)
            complete = (method == "isoexec_verify_after_wake" and isinstance(parameters, dict)
                        and parameters.get(RPC_REPLY_FLAG) is True
                        and isinstance(kwargs, dict) and kwargs.get("complete") is True)
            if complete:
                VLLM028ResidencyOwner(core).require_paused()
            rows = original(core, method, timeout=timeout, args=args, kwargs=parameters)
            if complete:
                _record_ready_weight_version(core, rows)
            return rows
        if version is not None:
            require_version(version)
        if args:
            raise Refusal("V2 native residency RPC accepts named arguments only")
        parameters = dict(kwargs or {})
        if method == "isoexec_participant_manifest":
            if parameters:
                raise Refusal("V2 native participant discovery accepts no arguments")
            return [participant_manifest(core, timeout=timeout)]
        operation = "sleep" if method == "isoexec_native_sleep" else "wake"
        # This version's RPC codec is validated before partial-wake recovery or
        # any other native memory mutation. The generic policy sees no tags/level.
        if operation == "sleep":
            if (
                set(parameters) != {"level"}
                or type(parameters["level"]) is not int
                or parameters["level"] not in (1, 2)
            ):
                raise Refusal("V2 native sleep requires level 1 or 2")
            request = parameters["level"]
        else:
            request = parameters.get("tags")
            if set(parameters) != {"tags"} or not isinstance(request, list):
                raise Refusal("V2 native wake requires weights/kv_cache tags")
        return update_residency(owner_factory(core), operation, request, timeout=timeout)

    setattr(controlled, "_isoexec_v2_residency", True)
    return controlled


def install() -> None:
    """Patch each EngineCore process, with version admission for reserved RPCs."""
    native = import_module("vllm")
    version = getattr(native, "__version__", None)
    if not isinstance(version, str) or not version:
        raise Refusal("V2 native residency requires an imported vLLM package version")
    core = import_module("vllm.v1.engine.core").EngineCore
    if not getattr(core.collective_rpc, "_isoexec_v2_residency", False):
        core.collective_rpc = owner_collective_rpc(core.collective_rpc, version=version)
    try:
        require_version(version)
    except Refusal:
        return  # Legacy V1 installs do not import or patch this DP-client ABI.
    client = import_module("vllm.v1.engine.core_client").DPLBAsyncMPClient
    if not getattr(client.call_utility_async, "_isoexec_all_dp_rpc", False):
        client.call_utility_async = all_dp_utility(client.call_utility_async, version=version)


__all__ = ["VLLM028ResidencyOwner", "install", "owner_collective_rpc", "require_version"]
