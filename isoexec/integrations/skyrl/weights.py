"""Logical, dtype-preserving weight extraction using SkyRL's bounded transport."""

import uuid
import torch
from isoexec import api
from isoexec.checks.weights import digest_stream, SENTINEL_HANDSHAKE, encode_json
from skyrl.backends.skyrl_train.weight_sync.base import WeightChunk
from skyrl.backends.skyrl_train.weight_sync import get_transfer_strategy
from skyrl.backends.skyrl_train.weight_sync.weight_extractor import WeightExtractor
from .buckets import yield_dtype_bucketed_chunks
from .scoring import _find_isoexec_stage
from .megatron import isoexec_placement_spec


class LogicalWeightExtractor(WeightExtractor):
    def __init__(self, worker, engine):
        self.stage = _find_isoexec_stage(worker.actor_module)
        if self.stage is None:
            raise RuntimeError("trainer.enable_isoexec requires an IsoExec model for weight sync")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.rank = rank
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
        header = self._header(torch.device("cuda", torch.cuda.current_device()))
        yield WeightChunk([SENTINEL_HANDSHAKE], ["torch.uint8"], [list(header.shape)], [header])
        receipt = {}
        # The whole model on every pipeline rank (api.weights alone is this rank's stage): a single
        # sender -- rank 0 for the NCCL broadcast, the engine's GPU for CUDA IPC -- holds every tensor.
        from isoexec.sync.pp_gather import pipeline_gathered_weights

        stream = pipeline_gathered_weights(self.stage.unified, dst=self.destination)
        yield from yield_dtype_bucketed_chunks(
            digest_stream(stream, weight_version=self._version(), receipt=receipt), self.bucket_bytes
        )
        api.record_weights(self.stage, digest=receipt["digest"], version=receipt["weight_version"])
        # ``dst_tp`` is the destination rank this stream was CUT for; the receiver prints the rank it IS
        # (``tp=``), so a log reader can tell a delivered stream from one delivered to the wrong worker.
        print(
            f"[ISOEXEC-WEIGHTS] sent version={receipt['weight_version']} sha256={receipt['digest']} rank={self.rank} "
            f"layout={self.layout} dst_tp={int(self.destination.tp.rank)}/{int(self.destination.tp.size)}",
            flush=True,
        )
        self.version += 1
