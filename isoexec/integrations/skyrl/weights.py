"""Logical, dtype-preserving weight extraction using SkyRL's bounded transport."""

import os
import uuid
from typing import Any

import torch

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.weights import SENTINEL_HANDSHAKE, digest_stream, encode_json
from isoexec.schema import Placement, PlacementSpec
from isoexec.sync.receiver import destination_identity
from isoexec.sync.transfer_plan import TransferCapabilities, plan_wire_transfer
from skyrl.backends.skyrl_train.weight_sync import get_transfer_strategy
from skyrl.backends.skyrl_train.weight_sync.base import WeightChunk, cuda_uuid_to_str
from skyrl.backends.skyrl_train.weight_sync.weight_extractor import WeightExtractor

from .buckets import yield_dtype_bucketed_chunks
from .inference import weight_sync_destinations
from .placement import pair_colocated_destinations
from .scoring import _find_isoexec_stage
from .producers import mesh_record


class LogicalWeightExtractor(WeightExtractor):
    @property
    def is_checkpoint_format(self) -> bool:
        """The canonical stream is applied to existing kernel storage."""
        return False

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
        self.producer_mesh = mesh_record(worker.get_mesh_rank())
        self.layout = (
            "local"
            if get_transfer_strategy(engine.weight_sync_backend, worker.cfg.placement.colocate_all) == "ipc"
            else "full"
        )
        from isoexec.runtimes.host_protocol import canonical_weight_host

        canonical = canonical_weight_host(self.stage)
        placement = (canonical.canonical_weight_transfer.placement if canonical is not None
                     else self.stage.unified.placement)
        if not isinstance(placement, Placement):
            raise TypeError("IsoExec weight extraction requires the source's actual Placement")
        self.transfer_plan = plan_wire_transfer(
            placement.ep.size, engine.expert_parallel_size,
            TransferCapabilities(matched_shard_stream=self.layout == 'local',
                                 uniform_collective_stream=True, expert_shard_routing=False),
        )
        self.layout = self.transfer_plan.layout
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
        self._completion = None

    @property
    def defers_prefix_cache_reset(self):
        from isoexec.runtimes.host_protocol import canonical_weight_host

        return canonical_weight_host(self.stage) is not None

    def completion_receipt(self):
        """Actual emitted version/digest for the controller's fleet transaction."""
        return self._completion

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
        result: list[Any] = [None]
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
        if destinations is None:
            raise Refusal("weight_sync.destination: trainer peers received no colocated worker mapping")
        dst = destinations[self.rank]
        self.destination = api.destination(self.destination_spec, rank=dst["tp"][0], ep_rank=dst["ep"][0])

    def _version(self):
        return f"{self.run_id}:{self.version + 1:020d}"

    def _reserve_version(self) -> str:
        """Reserve an attempt at the native rank-zero authority before writes.

        Failed streams consume their attempt number on every participant. Local
        completion cannot advance another rank's authority or stall its retry.
        """
        message = [(self.run_id, self.version + 1) if self.rank == 0 else None]
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(message, src=0)
        value = message[0]
        if (not isinstance(value, tuple) or len(value) != 2 or value[0] != self.run_id
                or type(value[1]) is not int or value[1] < 1):
            raise Refusal("weight_sync.version: missing native rank-zero attempt authority")
        self.version = value[1]
        return f"{value[0]}:{value[1]:020d}"

    def _header(self, device, *, version=None):
        if self.destination is None:
            raise Refusal("weight_sync.destination: colocated GPU pairing has not been validated")
        ready = getattr(self.stage, "require_weight_ready", None)
        if callable(ready):
            ready()
        handshake = api.handshake(self.stage)
        message = {
                "handshake": handshake,
                "weight_version": self._version() if version is None else version,
                "layout": self.layout,
                "destination": destination_identity(self.destination),
            }
        if self.defers_prefix_cache_reset:
            message["source_identity"] = handshake["source_identity"]
        return encode_json(message, device=device)

    @property
    def derives_metadata_from_chunks(self):
        return True

    def get_weight_metadata(self, dtype):
        raise RuntimeError("IsoExec weight metadata rides each bounded chunk; use derives_metadata_from_chunks")

    def extract_weights(self, dtype):
        assert self.stage is not None
        destination = self.destination
        if destination is None:
            raise Refusal("weight_sync.destination: colocated GPU pairing has not been validated")
        self._completion = None
        version = self._reserve_version()
        header = self._header(torch.device("cuda", torch.cuda.current_device()), version=version)
        yield WeightChunk([SENTINEL_HANDSHAKE], ["torch.uint8"], [list(header.shape)], [header])
        receipt = {}
        # Complete the weight stream across pipeline stages before selecting the transport sender.
        from isoexec.sync.pp_gather import pipeline_gathered_weights

        from isoexec.runtimes.host_protocol import canonical_weight_host

        source = self.stage if canonical_weight_host(self.stage) is not None else self.stage.unified
        stream = pipeline_gathered_weights(source, dst=destination)
        source_names = []

        def observed_stream():
            for name, tensor in stream:
                source_names.append(name)
                yield name, tensor

        yield from yield_dtype_bucketed_chunks(
            digest_stream(observed_stream(), weight_version=version, receipt=receipt), self.bucket_bytes
        )
        api.record_weights(self.stage, digest=receipt["digest"], version=receipt["weight_version"])
        self._completion = {
            "model_api_version": 2 if self.defers_prefix_cache_reset else 1,
            "weight_version": receipt["weight_version"], "source_sha256": receipt["digest"],
            "layout": self.layout, "rank": self.rank,
            "gpu_uuid": cuda_uuid_to_str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
            "destination": destination_identity(destination),
            "producer_mesh": self.producer_mesh, "count": receipt["count"], "source_names": source_names,
        }
        if self.defers_prefix_cache_reset:
            self._completion["source_identity"] = api.handshake(self.stage)["source_identity"]
        # Both axes identify the worker these bytes were cut for, independently of their digest.
        print(
            f"[ISOEXEC-WEIGHTS] sent version={receipt['weight_version']} sha256={receipt['digest']} rank={self.rank} "
            f"layout={self.layout} dst_tp={int(destination.tp.rank)}/{int(destination.tp.size)} "
            f"dst_ep={int(destination.ep.rank)}/{int(destination.ep.size)}",
            flush=True,
        )
