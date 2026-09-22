"""SkyRL's named-tensor envelope over the shared applied-byte receiver."""

import json
import logging
import os

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import (
    SENTINEL_CHUNK_HASHES,
    SENTINEL_DIGEST,
    SENTINEL_HANDSHAKE,
    SENTINEL_PREFIX,
    SENTINEL_VERSION,
    decode_json,
    is_newer,
    sentinel_bytes,
)
from isoexec.sync.receiver import WeightUpdate, destination_identity

logger = logging.getLogger(__name__)


class AppliedWeightReceiver:
    def isoexec_weight_sync_destination(self):
        placement = self.model_runner.model.placement
        return {
            "gpu_uuid": self.skyrl_get_gpu_uuid(),
            "destination": destination_identity(placement),
            "pp": [int(placement.pp.rank), int(placement.pp.size)],
        }

    def skyrl_start_weight_update(self, is_checkpoint_format=True):
        if hasattr(self, "_skyrl_weight_update_active") and self._skyrl_weight_update_active:
            raise Refusal("weight_sync: update already active")
        self._skyrl_weight_update_active = True
        # Current SkyRL's native IPC transport checks its shared reload state.
        self._weight_update_active = True
        self._weight_update_is_draft = False
        self._skyrl_is_checkpoint_format = False
        self._ix_update = None
        self._ix_digest = None
        self._ix_version = None
        self._ix_refusal_source = {}
        self._ix_refusal_expected = {}
        self._ix_refusal_sender = None

    def _skyrl_load_kernel_weights(self, weights):
        if not self._skyrl_weight_update_active:
            raise Refusal("weight_sync: update must start before payload")
        payload = []
        for name, tensor in weights:
            if name == SENTINEL_HANDSHAKE:
                if self._ix_update is not None or payload:
                    raise Refusal("handshake: duplicate or late weight update header")
                message = decode_json(tensor)
                wrapper = self.model_runner.model
                api.check(wrapper, message["handshake"])
                version = message["weight_version"]
                if not is_newer(version, api.handshake(wrapper)["weight_version"]):
                    raise Refusal("weight_version: update does not advance the current model")
                self._ix_update = WeightUpdate(
                    wrapper.core_model, version=version, layout=message["layout"],
                    destination=message.get("destination"),
                )
            elif name == SENTINEL_CHUNK_HASHES:
                if self._ix_refusal_sender is not None:
                    raise Refusal("weight_sync: duplicate chunk hashes")
                self._ix_refusal_sender = json.loads(sentinel_bytes(name, tensor).decode("utf-8"))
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
            from isoexec.debug.refusal.weights import hash_tensors
            from isoexec.sync.weights import local_weights

            source = hash_tensors(payload)
            self._ix_refusal_source.update(source)
            local = (
                list(local_weights(self._ix_update.model, payload, buffers=self._ix_update._buffers))
                if self._ix_update.layout == "full"
                else payload
            )
            self._ix_refusal_expected.update(hash_tensors(local) if self._ix_update.layout == "full" else source)
            self._ix_update.apply(payload)

    def skyrl_finish_weight_update(self):
        if not self._skyrl_weight_update_active or self._ix_update is None:
            raise Refusal("digests.weights: update has no payload or handshake")
        if self._ix_version != self._ix_update.version or self._ix_digest is None:
            raise Refusal("weight_version/digests.weights: absent or inconsistent completion sentinels")
        try:
            if self._ix_refusal_sender is None:
                raise Refusal("digests.weights: trainer per-chunk hashes missing")
            if self._ix_refusal_sender != self._ix_refusal_source:
                raise Refusal("digests.weights: trainer per-chunk hashes differ from received source")
            receipt = self._ix_update.finish(self._ix_digest, refresh=False)
        except Refusal as refusal:
            from isoexec.debug.refusal.capture import save_sync_failure

            try:
                save_sync_failure(
                    self._ix_update,
                    self._ix_refusal_expected,
                    self._ix_refusal_source,
                    self._ix_refusal_sender,
                    refusal,
                )
            except Exception:
                logger.exception("[ISOEXEC-WEIGHTS] failed to save sync-refusal artifacts")
            raise
        api.record_weights(self.model_runner.model, digest=receipt["applied_sha256"], version=receipt["weight_version"])
        # ``sha256`` is the digest of the bytes THIS worker installed (its local shards, its pipeline
        # stage); ``source_sha256`` is the digest of the stream it received, which `finish` has just
        # checked against the sender's -- the one a log reader can compare with a ``sent`` line. They
        # are the same number only for an unsharded, single-stage destination.
        # The live axes say WHICH worker acknowledged; the sender prints its ``dst_tp`` / ``dst_ep``.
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
        self._weight_update_active = False
        return receipt

    def isoexec_verify_after_wake(self):
        if not hasattr(self, "_ix_update"):
            # Initial checkpoint wake happens before the first trainer sync.
            return {"audited": False, "reason": "initial checkpoint, no trainer weight update yet"}
        if self._ix_update is None:
            raise Refusal("weight_sync: post-wake requires completed applied-weight verification")
        return self._ix_update.verify_after_wake()

    def isoexec_refusal_begin_step(self, run_name, step, request_map=None):
        from isoexec.debug.refusal.capture import EngineCapture

        import os

        import torch.distributed as dist

        identity = {"pid": os.getpid(), "rank": dist.get_rank() if dist.is_initialized() else os.environ.get("RANK", 0)}

        capture = getattr(self.model_runner, "_isoexec_refusal_capture", None)
        if capture is not None and capture.step == int(step):
            if capture.ended:
                raise Refusal("refusal capture: generation resumed after end-of-step hashing")
            capture.trace.request_map.update(request_map or {})
            return {"step": int(step), "started": True, "worker": identity}
        if self._ix_refusal_sender is None:
            raise Refusal("refusal capture: trainer source chunk hashes missing")
        capture = EngineCapture(
            self.model_runner, run_name, step, request_map, self._ix_refusal_expected, self._ix_refusal_sender
        )
        return {
            "step": int(step),
            "started": True,
            "worker": identity,
            "sync_mismatches": len(capture.sync_mismatches),
        }

    def isoexec_refusal_end_step(self):
        capture = getattr(self.model_runner, "_isoexec_refusal_capture", None)
        if capture is None:
            raise Refusal("refusal capture: end without begin")
        return capture.end()
