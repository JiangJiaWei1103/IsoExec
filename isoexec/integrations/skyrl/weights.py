"""Logical, dtype-preserving weight extraction using SkyRL's bounded transport."""

import os
import uuid

import torch

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import SENTINEL_CHUNK_HASHES, SENTINEL_HANDSHAKE, SENTINEL_PREFIX, digest_stream, encode_json
from isoexec.schema import PlacementSpec
from isoexec.sync.receiver import destination_identity
from skyrl.backends.skyrl_train.weight_sync import get_transfer_strategy
from skyrl.backends.skyrl_train.weight_sync.base import WeightChunk, cuda_uuid_to_str
from skyrl.backends.skyrl_train.weight_sync.weight_extractor import WeightExtractor

from .buckets import yield_dtype_bucketed_chunks
from .inference import weight_sync_destinations
from .placement import pair_colocated_destinations
from .scoring import _find_isoexec_stage


class LogicalWeightExtractor(WeightExtractor):
    def prepare_broadcast(self):
        """Install the weight-transfer channel contract before native group creation."""
        from isoexec.runtimes.vllm.nccl_channels import install_pynccl_channel_policy

        install_pynccl_channel_policy()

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
        target_ep = engine.expert_parallel_size if self.layout == "local" else 1
        self.destination_spec = PlacementSpec(
            tp=target_tp,
            ep=target_ep,
            dp=engine.data_parallel_size if target_ep > 1 else 1,
            leaves=8,
            side="engine",
            etp=target_tp if target_ep == 1 else 1,
        )
        self.destination = None if self.layout == "local" else api.destination(self.destination_spec)
        self.engine_shape = dict(
            tp=target_tp, ep=target_ep, dp=engine.data_parallel_size,
            pp=engine.pipeline_parallel_size, num_engines=engine.num_engines,
        )
        self.bucket_bytes = int(engine.weight_transfer_threshold_cuda_ipc_GB * 1024**3)
        run_id = [uuid.uuid4().hex if rank == 0 else None]
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(run_id, src=0)
        self.run_id = run_id[0]
        self.version = 0
        self.run_name = worker.cfg.run_name
        self.provenance_plan = None

    async def validate_placement(self, inference_client):
        if self.layout != "local":
            return
        dist = torch.distributed
        # Match SkyRL's broadcast placement guard: CUDA's current device is thread-local, while
        # LOCAL_RANK records the GPU Ray assigned in the preserved physical device namespace.
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        uuid = cuda_uuid_to_str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        trainer_uuids = [uuid]
        if dist.is_initialized():
            trainer_uuids = [None] * dist.get_world_size()
            dist.all_gather_object(trainer_uuids, uuid)
        result = [None]
        if self.rank == 0:
            try:
                reports = await weight_sync_destinations(inference_client)
                result[0] = (pair_colocated_destinations(trainer_uuids, reports, **self.engine_shape), None)
            except Exception as exc:
                result[0] = (None, str(exc))
        # Every trainer must refuse together, before any peer starts extraction collectives.
        if dist.is_initialized():
            dist.broadcast_object_list(result, src=0)
        destinations, error = result[0]
        if error is not None:
            raise Refusal(f"weight_sync.destination: cannot pair colocated workers: {error}")
        dst = destinations[self.rank]
        self.destination = api.destination(self.destination_spec, rank=dst["tp"][0], ep_rank=dst["ep"][0])

    def _version(self):
        return f"{self.run_id}:{self.version + 1:020d}"

    def _header(self, device):
        if self.destination is None:
            raise Refusal("weight_sync.destination: colocated GPU pairing has not been validated")
        return encode_json(
            {
                "handshake": api.handshake(self.stage),
                "weight_version": self._version(),
                "layout": self.layout,
                "destination": destination_identity(self.destination),
            },
            device=device,
        )

    @property
    def derives_metadata_from_chunks(self):
        return True

    def get_weight_metadata(self, dtype):
        raise RuntimeError("IsoExec weight metadata rides each bounded chunk; use derives_metadata_from_chunks")

    def extract_weights(self, dtype):
        from isoexec.debug.refusal.provenance import ReshardProof, collectively, model_plan
        from isoexec.debug.refusal.weights import (
            hash_tensors,
            record_trainer_sync,
            record_trainer_transport,
            resident_weights,
        )

        collectively(lambda: record_trainer_sync(self.stage, self._version(), run_name=self.run_name), "trainer-sync")
        if self.provenance_plan is None:
            self.provenance_plan = collectively(
                lambda: model_plan(self.stage.unified, self.destination), "provenance-plan-status"
            )
        proof = ReshardProof(self.stage, self.provenance_plan, self.rank)

        def source_tensors():
            resident, _ = resident_weights(self.stage.unified)
            yield from ((name, tensor) for name, tensor in resident.items() if name in self.provenance_plan.source[self.rank])

        proof.prepare(source_tensors())
        header = self._header(torch.device("cuda", torch.cuda.current_device()))
        yield WeightChunk([SENTINEL_HANDSHAKE], ["torch.uint8"], [list(header.shape)], [header])
        receipt = {}
        # The whole model on every pipeline rank (api.weights alone is this rank's stage): a single
        # sender -- rank 0 for the NCCL broadcast, the engine's GPU for CUDA IPC -- holds every tensor.
        from isoexec.sync.pp_gather import pipeline_gathered_weights

        stream = pipeline_gathered_weights(self.stage.unified, dst=self.destination)
        chunk_hashes = {}
        for chunk in yield_dtype_bucketed_chunks(
            digest_stream(stream, weight_version=self._version(), receipt=receipt), self.bucket_bytes
        ):
            payload = [
                (name, tensor)
                for name, tensor in zip(chunk.names, chunk.tensors, strict=True)
                if not name.startswith(SENTINEL_PREFIX)
            ]
            proof.check(payload)
            chunk_hashes.update(hash_tensors(payload))
            yield chunk
        proof.finish()
        encoded = encode_json(chunk_hashes, device=header.device)
        yield WeightChunk([SENTINEL_CHUNK_HASHES], ["torch.uint8"], [list(encoded.shape)], [encoded])

        def complete():
            api.record_weights(self.stage, digest=receipt["digest"], version=receipt["weight_version"])
            record_trainer_transport(self.stage, receipt)

        collectively(complete, "provenance-transport-complete")
        # Both axes identify the worker these bytes were cut for, independently of their digest.
        print(
            f"[ISOEXEC-WEIGHTS] sent version={receipt['weight_version']} sha256={receipt['digest']} rank={self.rank} "
            f"layout={self.layout} dst_tp={int(self.destination.tp.rank)}/{int(self.destination.tp.size)} "
            f"dst_ep={int(self.destination.ep.rank)}/{int(self.destination.ep.size)}",
            flush=True,
        )
        self.version += 1
