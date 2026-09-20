"""Logical, dtype-preserving weight extraction using SkyRL's bounded transport."""

import uuid

import torch

from isoexec import api
from isoexec.checks.weights import (
    SENTINEL_CHUNK_HASHES,
    SENTINEL_HANDSHAKE,
    SENTINEL_PREFIX,
    digest_stream,
    encode_json,
)
from skyrl.backends.skyrl_train.weight_sync import get_transfer_strategy
from skyrl.backends.skyrl_train.weight_sync.base import WeightChunk
from skyrl.backends.skyrl_train.weight_sync.weight_extractor import WeightExtractor

from .buckets import yield_dtype_bucketed_chunks
from .megatron import isoexec_placement_spec
from .scoring import _find_isoexec_stage


class LogicalWeightExtractor(WeightExtractor):
    def __init__(self, worker, engine):
        self.stage = _find_isoexec_stage(worker.actor_module)
        if self.stage is None:
            raise RuntimeError("trainer.enable_isoexec requires an IsoExec model for weight sync")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.layout = (
            "local"
            if get_transfer_strategy(engine.weight_sync_backend, worker.cfg.placement.colocate_all) == "ipc"
            else "full"
        )
        target_tp = engine.tensor_parallel_size if self.layout == "local" else 1
        self.destination = api.destination(
            isoexec_placement_spec(target_tp, side="engine"),
            rank=rank % target_tp,
        )
        self.bucket_bytes = int(engine.weight_transfer_threshold_cuda_ipc_GB * 1024**3)
        run_id = [uuid.uuid4().hex if rank == 0 else None]
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(run_id, src=0)
        self.run_id = run_id[0]
        self.version = 0
        self.run_name = worker.cfg.run_name
        self.provenance_plan = None

    def _version(self):
        return f"{self.run_id}:{self.version + 1:020d}"

    def _header(self, device):
        return encode_json(
            {"handshake": api.handshake(self.stage), "weight_version": self._version(), "layout": self.layout},
            device=device,
        )

    @property
    def derives_metadata_from_chunks(self):
        return True

    def get_weight_metadata(self, dtype):
        raise RuntimeError("IsoExec weight metadata rides each bounded chunk; use derives_metadata_from_chunks")

    def extract_weights(self, dtype):
        from isoexec.debug.refusal.provenance import ReshardProof, collectively, model_plan
        from isoexec.debug.refusal.weights import record_trainer_sync, record_trainer_transport

        collectively(
            lambda: record_trainer_sync(self.stage, self._version(), run_name=self.run_name),
            "provenance-resident-snapshot",
        )
        if self.provenance_plan is None:
            self.provenance_plan = collectively(
                lambda: model_plan(self.stage.unified, self.destination), "provenance-plan-status"
            )
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        proof = ReshardProof(self.stage, self.provenance_plan, rank)
        from isoexec.debug.refusal.weights import resident_weights

        def source_tensors():
            resident, _ = resident_weights(self.stage.unified)
            yield from ((n, t) for n, t in resident.items() if n in self.provenance_plan.source[rank])

        proof.prepare(source_tensors())
        header = self._header(torch.device("cuda", torch.cuda.current_device()))
        yield WeightChunk([SENTINEL_HANDSHAKE], ["torch.uint8"], [list(header.shape)], [header])
        receipt = {}
        stream = api.weights(self.stage.unified, dst=self.destination)
        from isoexec.debug.refusal.weights import hash_tensors

        chunk_hashes = {}
        for chunk in yield_dtype_bucketed_chunks(
            digest_stream(stream, weight_version=self._version(), receipt=receipt), self.bucket_bytes
        ):
            proof.check(
                (n, t) for n, t in zip(chunk.names, chunk.tensors, strict=True) if not n.startswith(SENTINEL_PREFIX)
            )
            chunk_hashes.update(
                hash_tensors(
                    (n, t) for n, t in zip(chunk.names, chunk.tensors, strict=True) if not n.startswith(SENTINEL_PREFIX)
                )
            )
            yield chunk
        proof.finish()
        hashes = encode_json(chunk_hashes, device=header.device)
        yield WeightChunk([SENTINEL_CHUNK_HASHES], ["torch.uint8"], [list(hashes.shape)], [hashes])

        def complete():
            api.record_weights(self.stage, digest=receipt["digest"], version=receipt["weight_version"])
            record_trainer_transport(self.stage, receipt)

        collectively(complete, "provenance-transport-complete")
        self.version += 1
