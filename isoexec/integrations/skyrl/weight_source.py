"""Stream registered Megatron weights to native vLLM logical names."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from isoexec.model.realization.tp import gather_weight, global_shape
from isoexec.sync.pp_gather import broadcast_stage_stream, stage_schedule
from isoexec.nn import LMHead


class IsoExecWeightSource(WeightSource):
    """A repeatable stream of full tensors from the current registered Parameters.

    Metadata and iteration use the same logical names, order, dtypes and shapes.
    Tied parameters are emitted once. Every model-parallel rank must iterate in
    the same order. The caller must finish optimizer writes before transfer begins.
    """

    def __init__(self, module: Any, dtype: torch.dtype) -> None:
        from megatron.core.utils import unwrap_model

        from isoexec.runtimes.megatron.model import MegatronModel

        if dtype != torch.bfloat16:
            raise ValueError("IsoExec weight sync requires torch.bfloat16")
        models = unwrap_model(list(module) if isinstance(module, (list, tuple)) else [module])
        if len(models) != 1 or not isinstance(models[0], MegatronModel):
            raise ValueError("IsoExec weight sync requires one native MegatronModel")
        self._module = models[0].graph_module
        self._tp_group = models[0].pg_collection.tp
        self._pp_group = models[0].pg_collection.pp
        self._head_name = next((str(node.target) for node in self._module.graph.nodes
                                if node.op == "call_module"
                                and isinstance(self._module.get_submodule(str(node.target)), LMHead)), None)

    def _parameters(self) -> Iterator[tuple[str, str, torch.nn.Parameter]]:
        prefix = self._head_name + "." if self._head_name is not None else None
        for logical_name, parameter in self._module.named_parameters():
            # The final stage's PP-tied head replicates the first stage's embedding.
            if getattr(parameter, "shared", False):
                continue
            name = ("head." + logical_name.removeprefix(prefix) if prefix and logical_name.startswith(prefix)
                    else "body." + logical_name)
            yield name, logical_name, parameter

    def _stage_metadata(self) -> list[list[tuple[str, torch.dtype, tuple[int, ...]]]]:
        tp_size = self._tp_group.size()
        local = [(name, parameter.dtype,
                  global_shape(self._module, logical_name, parameter, tp_size=tp_size, side="trainer"))
                 for name, logical_name, parameter in self._parameters()]
        if self._pp_group.size() == 1:
            return [local]
        stages: list = [None] * self._pp_group.size()
        torch.distributed.all_gather_object(stages, local, group=self._pp_group)
        return stages

    def metadata(self) -> list[ParamMeta]:
        """Describe the complete stream without copying parameter data."""
        stages = self._stage_metadata()
        stage_schedule(stages)  # a name advertised by two stages refuses
        return [ParamMeta(name, dtype, shape) for stage in stages for name, dtype, shape in stage]

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Gather TP shards and broadcast each stage's weights in metadata order on every rank."""
        local = ((name, gather_weight(self._module, logical_name, parameter.detach(), tp_group=self._tp_group,
                                      side="trainer"))
                 for name, logical_name, parameter in self._parameters())
        if self._pp_group.size() == 1:
            yield from local
            return
        schedule = stage_schedule(self._stage_metadata())
        device = next(self._module.parameters()).device
        for _, name, tensor in broadcast_stage_stream(schedule, local, group=self._pp_group, device=device):
            yield name, tensor


__all__ = ["IsoExecWeightSource"]
