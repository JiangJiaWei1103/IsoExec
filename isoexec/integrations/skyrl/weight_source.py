"""Stream registered Megatron weights to native vLLM logical names."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from isoexec.model.realization.tp import gather_weight, global_shape
from isoexec.nn import LMHead


class IsoExecWeightSource(WeightSource):
    """A repeatable PP1 stream of full tensors from current registered Parameters.

    Metadata and iteration use the same logical names, order, dtypes and shapes.
    Tied parameters are emitted once. Every TP rank must iterate in the same
    order. The caller must finish optimizer writes before transfer begins.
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
        self._head_name = next(str(node.target) for node in self._module.graph.nodes
                               if node.op == "call_module"
                               and isinstance(self._module.get_submodule(str(node.target)), LMHead))

    def _parameters(self) -> Iterator[tuple[str, str, torch.nn.Parameter]]:
        prefix = self._head_name + "."
        for logical_name, parameter in self._module.named_parameters():
            name = ("head." + logical_name.removeprefix(prefix) if logical_name.startswith(prefix)
                    else "body." + logical_name)
            yield name, logical_name, parameter

    def metadata(self) -> list[ParamMeta]:
        """Describe the next pass without copying parameter data."""
        tp_size = self._tp_group.size()
        return [ParamMeta(name, parameter.dtype,
                          global_shape(self._module, logical_name, parameter, tp_size=tp_size, side="trainer"))
                for name, logical_name, parameter in self._parameters()]

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Gather current TP shards and yield full tensors in metadata order."""
        for name, logical_name, parameter in self._parameters():
            yield name, gather_weight(self._module, logical_name, parameter.detach(), tp_group=self._tp_group,
                                      side="trainer")


__all__ = ["IsoExecWeightSource"]
