"""Verified logical weight updates over slime's colocated Ray transport."""

from __future__ import annotations

import json
import math
import uuid
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Mapping, Sequence

    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.optimizer.optimizer import MegatronOptimizer
    from ray.actor import ActorHandle

    from isoexec.runtimes.megatron.host import IsoExecModel


class _RayEngine:
    def __init__(self, actor: ActorHandle):
        self.actor = actor

    def pause_generation(self) -> Any:
        import ray

        return ray.get(self.actor.pause_generation.remote())

    def continue_generation(self) -> Any:
        import ray

        return ray.get(self.actor.continue_generation.remote())

    def get_weights_by_name(self, name: str, truncate_size: int) -> Any:
        import ray

        return ray.get(self.actor.get_weights_by_name.remote(name, truncate_size))

    def update_weights_from_tensor(self, named_tensors, load_format: str, flush_cache: bool) -> tuple[bool, str]:
        import ray

        from isoexec.runtimes.sglang.weights import split_sentinels
        from slime.backends.megatron_utils.sglang import MultiprocessingSerializer

        _, weight_version, _, message = split_sentinels(named_tensors)
        publish_version = message is not None and message.get("weight_sync", {}).get("phase") == "end"
        serialized = MultiprocessingSerializer.serialize(named_tensors, output_str=True)
        request = {
            "serialized_named_tensors": [serialized],
            "load_format": load_format,
            "flush_cache": flush_cache,
        }
        if publish_version:
            request["weight_version"] = weight_version
        result = ray.get(self.actor.update_weights_from_tensor.remote(**request))
        if not isinstance(result, dict):
            return False, f"unexpected SGLang response {result!r}"
        return bool(result.get("success")), str(result.get("message", ""))

    def flush_cache(self) -> bool:
        import ray

        ray.get(self.actor.flush_cache.remote())
        return True


class WeightUpdater:
    """Use IsoExec weight sync because slime's HF converter cannot verify the applied weights."""

    def __init__(self, args: Namespace, model: Sequence[torch.nn.Module]) -> None:
        from megatron.core.distributed import DistributedDataParallel as DDP

        from isoexec.runtimes.megatron.host import IsoExecModel

        if len(model) != 1 or not isinstance(model[0], DDP) or not isinstance(model[0].module, IsoExecModel):
            raise TypeError("slime IsoExec weight sync requires one DDP-wrapped IsoExecModel")
        if args.update_weight_buffer_size <= 0:
            raise ValueError("update_weight_buffer_size must be positive")
        self.args = args
        self.model: IsoExecModel = model[0].module
        self.run_id = uuid.uuid4().hex
        self.completed_optimizer_steps = 0
        self.synced_optimizer_steps: int | None = None
        self.engine: _RayEngine | None = None
        self.update_weight_metrics: dict[str, float] = {}

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        del rollout_engine_lock, engine_parallel_configs
        if len(rollout_engines) != 1:
            raise ValueError(f"slime IsoExec weight sync requires one engine, got {len(rollout_engines)}")
        if engine_gpu_counts is not None and list(engine_gpu_counts) != [1]:
            raise ValueError(f"slime IsoExec weight sync requires engine_gpu_counts=[1], got {engine_gpu_counts!r}")
        if engine_gpu_offsets is not None and list(engine_gpu_offsets) != [0]:
            raise ValueError(f"slime IsoExec weight sync requires engine_gpu_offsets=[0], got {engine_gpu_offsets!r}")
        self.engine = _RayEngine(rollout_engines[0])

    def pop_metrics(self) -> dict[str, float]:
        metrics, self.update_weight_metrics = self.update_weight_metrics, {}
        return metrics

    def finish_optimizer_step(
        self,
        optimizer: MegatronOptimizer,
        model: Sequence[DDP],
        grad_norm: float,
    ) -> None:
        """Complete copy-back and record one optimizer step eligible for sync."""
        from isoexec.runtimes.megatron.optimizer_sync import finish_optimizer_step

        grad_norm = float(grad_norm)
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"slime IsoExec optimizer step produced non-finite grad_norm={grad_norm}")
        finish_optimizer_step(optimizer, model)
        self.completed_optimizer_steps += 1
        receipt = {
            "completed_optimizer_steps": self.completed_optimizer_steps,
            "grad_norm": grad_norm,
        }
        print("ISOEXEC_SLIME_OPTIMIZER_STEP=" + json.dumps(receipt, sort_keys=True), flush=True)

    @torch.no_grad()
    def update_weights(self) -> None:
        if self.engine is None:
            raise RuntimeError("slime IsoExec weight updater is not connected to an engine")
        completed_optimizer_steps = self.completed_optimizer_steps
        if completed_optimizer_steps == self.synced_optimizer_steps:
            return

        from isoexec import api
        from isoexec.runtimes.host_protocol import logical_model
        from isoexec.runtimes.sglang.weights import run_update_protocol
        from isoexec.schema import PlacementSpec

        placement = logical_model(self.model).placement
        dst = api.destination(
            PlacementSpec(
                tp=1,
                ep=1,
                etp=1,
                dp=1,
                side="engine",
                leaves=placement.leaves,
                leaf_dtype=placement.leaf_dtype,
            )
        )
        weight_version = f"{self.run_id}:{completed_optimizer_steps + 1:020d}"
        weights = api.weights(self.model, dst=dst)
        try:
            receipt = run_update_protocol(
                self.engine,
                weights,
                weight_version,
                sender=self.model,
                layout="full",
                bucket_bytes=self.args.update_weight_buffer_size,
                device=next(self.model.parameters()).device,
            )
        finally:
            weights.close()

        self.synced_optimizer_steps = completed_optimizer_steps
        self.update_weight_metrics = {
            "weight_sync/wall_s": receipt["wall_s"],
            "weight_sync/n_tensors": float(receipt["n_tensors"]),
        }
        receipt["completed_optimizer_steps"] = completed_optimizer_steps
        print("ISOEXEC_SLIME_SYNC=" + json.dumps(receipt, sort_keys=True), flush=True)


__all__ = ["WeightUpdater"]
