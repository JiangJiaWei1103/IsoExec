"""SkyRL's named-tensor envelope over the shared applied-byte receiver."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from functools import wraps
import os
import socket
from typing import Any, ParamSpec, TypeVar, cast

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import (
    SENTINEL_DIGEST,
    SENTINEL_HANDSHAKE,
    SENTINEL_PREFIX,
    SENTINEL_VERSION,
    decode_json,
    is_newer,
    sentinel_bytes,
)
from isoexec.sync.receiver import WeightUpdate, destination_identity
from isoexec.sync.v2_receiver import V2WeightUpdate
from isoexec.runtimes.vllm.participants import worker_identity
from isoexec.runtimes.weight_session import NativeWeightUpdateSession
from isoexec.runtimes.vllm.weight_session_v028 import native_weight_session
from isoexec.runtimes.vllm.rpc_v028 import RPC_REPLY_FLAG, rpc_core_id, rpc_slot, rpc_slots
from isoexec.schema import ShardError
from isoexec.runtimes.engine_ops import BindingError


def _v2_host(receiver):
    """Select the explicit V2 host before consulting any legacy model schema."""
    from isoexec.runtimes.vllm.v2 import V2VLLMWrapper

    runner = getattr(receiver, "model_runner", None)
    if runner is None:
        return None  # Preserve the legacy empty pre-initialization bracket.
    # The production runner may wrap .model in CUDAGraphWrapper. Its native
    # accessor unwraps exactly those wrappers and returns the execution owner.
    getter = getattr(runner, "get_model", None)
    wrapper = getter() if callable(getter) else runner.model
    return wrapper if isinstance(wrapper, V2VLLMWrapper) else None


def _rpc_identity(receiver) -> dict[str, Any]:
    """Failure identity never consults model readiness or revalidates placement."""
    identity = {"process_id": f"{socket.gethostname()}:{os.getpid()}", "worker_rank": getattr(receiver, "rank", None)}
    try:
        parallel = receiver.vllm_config.parallel_config
        identity.update(slot_id=rpc_slot(parallel, receiver.rank), rpc_core=rpc_core_id(parallel))
    except Exception as error:
        identity["identity_error_type"] = type(error).__name__
    cached = getattr(receiver, "_isoexec_rpc_physical_identity", None)
    if isinstance(cached, dict):
        identity.update({key: cached[key] for key in ("gpu_uuid", "participant", "native_world") if key in cached})
    return identity


_P = ParamSpec("_P")
_R = TypeVar("_R")


def v2_rpc_reply(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Keep recoverable worker refusals inside a successful native queue reply.

    Only the pinned native Core adds this private dispatch flag. Direct Python
    calls and V1 RPCs keep their exception contract; dead processes or broken
    CUDA/NCCL contexts are not treated as recoverable admission errors.
    """
    @wraps(function)
    def replied(*args: _P.args, **kwargs: _P.kwargs):
        receiver = cast("AppliedWeightReceiver", args[0] if args else kwargs.get("self"))
        protocol = kwargs.pop(RPC_REPLY_FLAG, False)
        if not protocol:
            return function(*args, **kwargs)
        host = None
        try:
            host = _v2_host(receiver)
            settings = (getattr(getattr(receiver, "vllm_config", None), "additional_config", None) or {}).get("isoexec") or {}
            if host is None and (settings.get("model_source") or {}).get("api_version") != 2:
                raise Refusal("V2 structured RPC reply requires an explicitly selected native model")
            result = function(*args, **kwargs)
        except (Refusal, ShardError, BindingError, ValueError, TypeError) as error:
            readonly = function.__name__ in ("isoexec_weight_sync_destination", "isoexec_native_residency_status",
                                             "isoexec_applied_weight_update", "isoexec_committed_weight_update")
            if host is not None and not readonly:
                receiver._fail_v2_update(host, error)
            return {"model_api_version": 2, "status": "error", "phase": "REFUSED" if readonly else "FAILED", "operation": function.__name__,
                    "error_type": f"{type(error).__module__}.{type(error).__qualname__}", "error": str(error),
                    **_rpc_identity(receiver)}
        return {"model_api_version": 2, "status": "ok", "operation": function.__name__,
                **_rpc_identity(receiver), **(dict(result) if isinstance(result, dict) else {})}
    # Calls within the declared direct signature return the original result.
    # The private RPC dispatch flag is outside that signature and opts into an
    # envelope consumed by the dynamic native RPC boundary, not direct callers.
    return cast(Callable[_P, _R], replied)


class AppliedWeightReceiver:
    # SkyRL supplies the native runner and transport UUID accessor on this mixin.
    model_runner: Any
    skyrl_get_gpu_uuid: Callable[[], str]
    _ix_update: WeightUpdate | V2WeightUpdate | None
    _ix_digest: str | None
    _ix_version: str | None
    _ix_applied_receipt: dict[str, Any] | None
    _ix_native_session: NativeWeightUpdateSession

    def _abort_v2_update(self, host, reason: str) -> None:
        """Close the local native bracket even if host failure cleanup raises."""
        session = getattr(self, "_ix_native_session", None)
        try:
            if session is not None:
                session.abort()
        finally:
            try:
                host.fail_weight_update(reason)
            finally:
                self._skyrl_weight_update_active = False
                self._ix_applied_receipt = None

    def _fail_v2_update(self, host, error: BaseException) -> None:
        """Retain the primary failure while recording any cleanup failure."""
        try:
            self._abort_v2_update(host, str(error))
        except BaseException as cleanup_error:
            error.add_note(f"Local weight-update abort also failed: {cleanup_error!r}")

    def _v2_physical_receipt(self, host, receipt):
        return dict(receipt, gpu_uuid=self.skyrl_get_gpu_uuid(), **worker_identity(self, host.placement))

    @v2_rpc_reply
    def isoexec_weight_sync_destination(self):
        host = _v2_host(self)
        model = host if host is not None else getattr(getattr(self, "model_runner", None), "model", None)
        if model is None or not hasattr(model, "placement"):
            raise Refusal("weight_sync.destination: native model placement has not been installed")
        placement = model.placement
        report = {
            "gpu_uuid": self.skyrl_get_gpu_uuid(),
            "destination": destination_identity(placement),
            "pp": [int(placement.pp.rank), int(placement.pp.size)],
        }
        # The native worker owns its mutable configuration. This mixin reads
        # only the independently declared RPC roster, without redeclaring that
        # owner's field with an incompatible narrower mutable type.
        config = getattr(self, "vllm_config", None)
        parallel = getattr(config, "parallel_config", None)
        world = getattr(parallel, "world_size", None)
        if parallel is None or type(world) is not int or world < 1:
            raise Refusal("weight_sync.destination: native executor world size is unavailable")
        report.update(model_api_version=2 if host is not None else 1,
                      expected_rpc_ranks=list(range(world)),
                      expected_rpc_slots=rpc_slots(parallel),
                      **worker_identity(self, placement))
        self._isoexec_rpc_physical_identity = dict(report)
        if host is not None:
            from isoexec.runtimes.vllm.state_providers import sleep_levels

            report["source_identity"] = host.weight_sync_identity
            report["native_sleep_levels"] = list(sleep_levels(host.runtime.prepared.preparation.metadata.contract))
        return report

    @v2_rpc_reply
    def skyrl_start_weight_update(self, is_checkpoint_format=True):
        if hasattr(self, "_skyrl_weight_update_active") and self._skyrl_weight_update_active:
            raise Refusal("weight_sync: update already active")
        host = _v2_host(self)
        if host is not None:
            session = getattr(self, "_ix_native_session", None)
            if session is None:
                session = native_weight_session(self, host)
                self._ix_native_session = session
            session.validate(is_checkpoint_format=is_checkpoint_format)
            try:
                host.start_weight_update()
                session.start(is_checkpoint_format=is_checkpoint_format)
            except BaseException as exc:
                self._fail_v2_update(host, exc)
                raise
        else:
            # Preserve the existing V1 transport bracket.
            self._weight_update_active = True
            self._weight_update_is_draft = False
        self._skyrl_weight_update_active = True
        self._skyrl_is_checkpoint_format = False
        self._ix_update = None
        self._ix_digest = None
        self._ix_version = None
        self._ix_applied_receipt = None

    @v2_rpc_reply
    def isoexec_prepare_weight_update(self):
        host = _v2_host(self)
        if host is None or getattr(self, "_skyrl_weight_update_active", False):
            raise Refusal("weight_sync.prepare: requires an idle V2 transport owner")
        host.prepare_weight_update()
        self._ix_applied_receipt = None
        return dict(self.isoexec_weight_sync_destination(), status="ok", phase="UPDATING")

    @v2_rpc_reply
    def isoexec_native_residency_status(self):
        if _v2_host(self) is None:
            raise Refusal("weight_sync.residency: native owner status requires V2")
        return dict(self.isoexec_weight_sync_destination(), status="ok")

    def _skyrl_load_kernel_weights(self, weights):
        try:
            self._isoexec_load_kernel_weights(weights)
        except BaseException as exc:
            host = _v2_host(self)
            if host is not None:
                self._fail_v2_update(host, exc)
            raise

    def _isoexec_load_kernel_weights(self, weights):
        if not self._skyrl_weight_update_active:
            raise Refusal("weight_sync: update must start before payload")
        payload = []
        for name, tensor in weights:
            if name == SENTINEL_HANDSHAKE:
                if self._ix_update is not None or payload:
                    raise Refusal("handshake: duplicate or late weight update header")
                message = decode_json(tensor)
                host = _v2_host(self)
                wrapper = host if host is not None else self.model_runner.model
                api.check(wrapper, message["handshake"])
                version = message["weight_version"]
                if not is_newer(version, api.handshake(wrapper)["weight_version"]):
                    raise Refusal("weight_version: update does not advance the current model")
                if host is None:
                    self._ix_update = WeightUpdate(
                        wrapper.core_model, version=version, layout=message["layout"],
                        destination=message.get("destination"),
                    )
                else:
                    self._ix_update = host.begin_weight_update(
                        version=version, source_identity=message.get("source_identity"),
                        layout=message["layout"], destination=message.get("destination"),
                    )
            elif name == SENTINEL_VERSION:
                if self._ix_version is not None:
                    raise Refusal("weight_version: duplicate sentinel")
                self._ix_version = sentinel_bytes(name, tensor).decode("utf-8")
            elif name == SENTINEL_DIGEST:
                if self._ix_digest is not None:
                    raise Refusal("digests.weights: duplicate sentinel")
                self._ix_digest = sentinel_bytes(name, tensor).hex()
            elif name.startswith(SENTINEL_PREFIX):
                raise Refusal(f"weight_sync: unknown sentinel {name}")
            else:
                if self._ix_update is None:
                    raise Refusal("handshake: no handshake message from the peer before weight payload")
                payload.append((name, tensor))
        if payload:
            update = self._ix_update
            if update is None:
                raise Refusal("handshake: weight payload has no active receiver")
            update.apply(payload)

    @v2_rpc_reply
    def skyrl_finish_weight_update(self):
        try:
            return self._isoexec_finish_weight_update()
        except BaseException as exc:
            host = _v2_host(self)
            if host is not None:
                self._fail_v2_update(host, exc)
            raise

    def _isoexec_finish_weight_update(self):
        if not self._skyrl_weight_update_active or self._ix_update is None:
            raise Refusal("digests.weights: update has no payload or handshake")
        if self._ix_version != self._ix_update.version or self._ix_digest is None:
            raise Refusal("weight_version/digests.weights: absent or inconsistent completion sentinels")
        host = _v2_host(self)
        if host is None:
            if not isinstance(self._ix_update, WeightUpdate):
                raise Refusal("weight_sync.session: V1 host has a mismatched receiver")
            receipt = self._ix_update.finish(self._ix_digest, refresh=False)
            api.record_weights(self.model_runner.model, digest=receipt["applied_sha256"], version=receipt["weight_version"])
        else:
            # APPLIED is deliberately blocked. Fleet verification, usable cache
            # restoration and explicit commit precede publishing this version.
            receipt = host.finish_weight_update(self._ix_digest)
            self._ix_native_session.finish()
            receipt = self._v2_physical_receipt(host, receipt)
            self._ix_applied_receipt = deepcopy(receipt)
        # Keep the installed local-shard digest separate from the verified incoming-stream digest.
        placement = getattr(self.model_runner.model, "placement", None)
        where = (
            ""
            if placement is None
            else f" tp={int(placement.tp.rank)}/{int(placement.tp.size)} pp={int(placement.pp.rank)}/{int(placement.pp.size)}"
            f" ep={int(placement.ep.rank)}/{int(placement.ep.size)}"
        )
        print(
            f"[ISOEXEC-WEIGHTS] applied version={receipt['weight_version']} sha256={receipt['applied_sha256']} "
            f"pid={os.getpid()} source_sha256={receipt['source_sha256']} layout={receipt['layout']} "
            f"updated={receipt['updated']}{where}",
            flush=True,
        )
        self._skyrl_weight_update_active = False
        if host is None:
            self._weight_update_active = False
        return receipt

    @v2_rpc_reply
    def isoexec_verify_after_wake(self):
        host = _v2_host(self)
        if host is not None:
            return self._v2_physical_receipt(host, host.verify_after_wake())
        if not hasattr(self, "_ix_update"):
            # Initial checkpoint wake happens before the first trainer sync.
            return {"audited": False, "reason": "initial checkpoint, no trainer weight update yet"}
        if self._ix_update is None:
            raise Refusal("weight_sync: post-wake requires completed applied-weight verification")
        receipt = self._ix_update.verify_after_wake()
        installed = api.handshake(self.model_runner.model)
        if (installed["weight_version"] != receipt["weight_version"]
                or installed["digests"]["weights"] != receipt["applied_sha256"]):
            raise Refusal("weight_sync.readback: installed V1 version/digest differs from its verified update")
        return dict(receipt, **self.isoexec_weight_sync_destination(), audited=True, status="ok", phase="VERIFIED")

    @v2_rpc_reply
    def isoexec_commit_weight_update(self, version, permit):
        host = _v2_host(self)
        if host is None:
            raise Refusal("weight_sync.commit: fleet commit requires a V2 synchronization host")
        gpu_uuid = self.skyrl_get_gpu_uuid()
        physical = worker_identity(self, host.placement)
        receipt = host.commit_weight_update(version, permit, gpu_uuid=gpu_uuid,
                                            process_id=physical["process_id"], slot_id=physical["slot_id"],
                                            native_participant=physical["participant"])
        return self._v2_physical_receipt(host, receipt)

    @v2_rpc_reply
    def isoexec_applied_weight_update(self):
        """Read the retained APPLIED receipt without changing local readiness."""
        if _v2_host(self) is None or getattr(self, "_ix_applied_receipt", None) is None:
            raise Refusal("weight_sync.receipt: this worker has no completed V2 APPLIED update")
        return deepcopy(self._ix_applied_receipt)

    @v2_rpc_reply
    def isoexec_committed_weight_update(self):
        host = _v2_host(self)
        if host is None or getattr(self, "_weight_update_active", False):
            raise Refusal("weight_sync.version: native update has not finished")
        host.require_execution_ready()
        return dict(self.isoexec_weight_sync_destination(), status="ok", phase="READY",
                    weight_version=host._synchronization().version)

    @v2_rpc_reply
    def isoexec_abort_weight_update(self, reason):
        host = _v2_host(self)
        if host is None:
            raise Refusal("weight_sync.abort: fleet abort requires a V2 synchronization host")
        self._abort_v2_update(host, str(reason))
        return {"model_api_version": 2, "phase": "FAILED", "reason": str(reason)}
