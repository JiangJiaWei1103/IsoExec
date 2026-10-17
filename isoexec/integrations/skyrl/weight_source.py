"""vLLM ``WeightSource`` implementation over an IsoExec Unified Model."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from isoexec.runtimes.host_protocol import canonical_weight_host
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import torch_dtype
from isoexec.sync.pp_gather import pipeline_gathered_weights
from isoexec.sync.v2 import require_same_emission_plans


class IsoExecWeightSource(WeightSource):
    """``WeightSource`` over a V2 Megatron model.

    ``metadata`` reads the global source geometry, which contains the global
     shape. So, there's no collective.

    Args:
        module: the actor module on the current trainer rank.
        dtype: inference dtype.
    """

    def __init__(self, module: Any, dtype: torch.dtype) -> None:
        if dtype != torch.bfloat16:
            raise ValueError(f"IsoExec weight sync requires torch.bfloat16, got {dtype}")
        chunks = module if isinstance(module, (list, tuple)) else (module,)
        hosts = []
        for chunk in chunks:
            host = canonical_weight_host(chunk)
            if host is not None:
                hosts.append(host)
        # TODO(jiangjiawei1103): Revisit canonical weight host; seems overengineering.
        # TODO(jiangjiawei1103): Define WeightSource aggregation for multiple model chunks and
        # virtual_pipeline_model_parallel_size instead of requiring exactly one host per trainer rank.
        if len(hosts) != 1:
            raise ValueError(
                f"IsoExec weight sync requires exactly one V2 canonical weight host per trainer rank, got {len(hosts)}"
            )
        self._source_host = hosts[0]
        transfer = self._source_host.canonical_weight_transfer

        # SkyRL constructs this WeightSource on every trainer rank before it
        # initializes NCCL or IPC. For both transports, item i must name the same
        # tensor on every rank. Refuse different ordered emission_plans now,
        # before an inference worker starts waiting for tensor i.
        # TODO(jiangjiawei1103): Revisit whether WeightSource ordering needs the full
        # PlacementEmissionPlan abstraction or only a smaller rank-agreed ordered name list.
        require_same_emission_plans(transfer.ownership)

        # This Placement describes the requested output tensors, not the trainer
        # or inference topology. Every axis is size 1 so the export path
        # reconstructs full tensors; each vLLM worker later slices its local shard.
        # TODO(jiangjiawei1103): Revisit a shard-aware transport contract so trainer ranks do not
        # reconstruct full tensors that each inference rank immediately slices to its PreparedStage shard.
        self._full_tensor_dst = trivial_placement(side="engine")
        self._metadata = tuple(transfer.whole_model_metadata())

    def metadata(self) -> list[ParamMeta]:
        return [ParamMeta(name, torch_dtype(dtype), tuple(shape)) for name, dtype, shape in self._metadata]

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        yield from pipeline_gathered_weights(self._source_host, dst=self._full_tensor_dst)


__all__ = ["IsoExecWeightSource"]
