"""Stream registered Megatron weights to native vLLM logical names."""

from __future__ import annotations

from functools import cached_property

from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from isoexec.runtimes.megatron.weight_source import MegatronWeightSource


class IsoExecWeightSource(MegatronWeightSource, WeightSource):
    """``MegatronWeightSource`` under vLLM 0.33's ``WeightSource`` contract.

    vLLM requires ``metadata`` to be a cached property of ``ParamMeta`` records: engines read it every
    round. The caller must finish optimizer writes before transfer begins.
    """

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        return [ParamMeta(name, dtype, shape) for name, dtype, shape in MegatronWeightSource.metadata.func(self)]


__all__ = ["IsoExecWeightSource"]
