"""vLLM native runtime model built from an IsoExec stage definition.

``VllmModel`` interface:
- owns an isolated FX GraphModule split into body and head
- binds inference ops
- materializes states (allocating parameters/buffers, loading weights)
- exposes the native vLLM model interfaces
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import torch
from torch import nn

from isoexec.model.realization.graph import clone_graph_module
from isoexec.model.realization.storage import allocate_tensors
from isoexec.model.realization.tp import (
    global_shape,
    set_local_dims,
    shard_parameter_shapes,
    slice_weight,
)
from isoexec.model.realization.weights import load_weights
from isoexec.model.v2.partition import StageDefinition
from isoexec.nn import Attention, Embedding
from isoexec.runtimes.engine_ops import gather_vocab

from ._binding import bind_attention_cores, bind_body_ops, bind_gdn_cores, bind_head_ops
from ._definition import _split_body_and_head
from ._inputs import engine_sequence_context

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFunc
    from vllm.sequence import IntermediateTensors


class VllmModel(nn.Module):
    """An isolated PP1 vLLM native runtime model with allocated TP-local state.

    Construction clones ``definition.module``, splits it into body and head,
    and preserves local parameter ties, tensor dtypes, and module training
    modes. Body logical names gain the ``body.`` prefix; the output head is
    registered as ``head``. Parameters and meta buffers remain uninitialized
    until weight loading.

    Attention cores use registered native KV cache layers; GDN cores use
    registered CPR pool buffers and native request metadata.

    The caller must construct this model within vLLM's configuration and
    allocation context. State is allocated on the worker's current CUDA device.

    Args:
        definition: Local stage definition containing the source graph.
        hf_config: Root HF configuration for weight conversion.
        vllm_config: vLLM configuration requiring a PP size of one, a TP size
            matching the native TP group, BF16 parameters, eager mode, and
            quantization off. It also supplies the KV length upper bound.
        prefix: Prefix of native layer names registered in vLLM's forward
            context.

    Attributes:
        body: FX graph module returning the output head's hidden states.
        head: LMHead sharing the body's embedding parameter when tied.
    """

    def __init__(
        self,
        definition: StageDefinition,
        *,
        hf_config: PretrainedConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("VllmModel construction currently requires pipeline_parallel_size=1")
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("VllmModel construction requires BF16 parameters")
        if not vllm_config.model_config.enforce_eager:
            raise ValueError("VllmModel construction requires enforce_eager=True")
        if vllm_config.quant_config is not None:
            raise ValueError("VllmModel construction requires quantization off")
        if any(not parameter.is_meta for parameter in definition.module.parameters()):
            raise ValueError("VllmModel construction requires meta parameters")

        from vllm.distributed import get_tp_group

        super().__init__()
        self.hf_config = hf_config
        self.vllm_config = vllm_config
        tp_group = get_tp_group().device_group
        if tp_group.size() != vllm_config.parallel_config.tensor_parallel_size:
            raise ValueError("VllmModel construction requires matching TP config and group size")

        # StageDefinition.module must remain read-only. self.body reuses graph
        # module object, so don't set self.graph_module.
        graph_module = clone_graph_module(definition.module)
        self.body, self.head = _split_body_and_head(graph_module)
        # Shard meta shapes before allocation so only TP-local storage is allocated.
        shard_parameter_shapes(self, tp_size=tp_group.size(), side="engine")
        set_local_dims(self, tp_size=tp_group.size())
        # Allocate both children together to preserve the embedding/head tie.
        allocate_tensors(self, device=torch.device("cuda", torch.cuda.current_device()))
        # TODO(jiangjiawei1103): Review binding details.
        # Body ops precede cores: they declare the Attention/GDN core and GDN conv
        # slots unbound, which would overwrite cores bound earlier.
        bind_body_ops(self.body, tp_group=tp_group)
        bind_head_ops(self.head, tp_group=tp_group)
        # Cores follow allocation: GDN state pools borrow the GDN weights, and
        # allocation replaces the meta Parameters they would otherwise capture.
        bind_attention_cores(self.body, vllm_config=vllm_config, prefix=prefix)
        bind_gdn_cores(self.body, vllm_config=vllm_config, prefix=prefix)
        self.training = self.body.training
        self._mrope = any(
            isinstance(module, Attention) and module.mrope_section is not None for module in self.body.modules()
        )
        self._embedding_name = next(
            str(node.target)
            for node in self.body.graph.nodes
            if node.op == "call_module" and isinstance(self.body.get_submodule(str(node.target)), Embedding)
        )
        self._loaded_weights: set[nn.Parameter] | None = None
        self._weight_update_failed = False

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.body.get_submodule(self._embedding_name)(input_ids)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[object],
    ) -> tuple[torch.Tensor, int]:
        """Return text positions on three MRoPE rows and a zero position delta."""
        if mm_features:
            raise ValueError("VllmModel supports text-only MRoPE positions")
        positions = torch.arange(len(input_tokens), dtype=torch.int64)
        return positions.unsqueeze(0).expand(3, -1), 0

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, torch.dtype]:
        """Return native Mamba page dtypes from the model and cache configuration."""
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return native Mamba page shapes matching the selected CPR page policy."""
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

        from isoexec.ops.gdn.shared.gdn_ops import GDN_CPR_MIN_STATE_SHAPES, gdn_cpr_min_pages

        if gdn_cpr_min_pages():
            return GDN_CPR_MIN_STATE_SHAPES
        config = vllm_config.model_config.hf_text_config
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        """Return the native conv and SSM page copy functions."""
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator

        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute body forward and return hidden states.

        Request boundaries come from ForwardContext. Metadata-free profiling
        represents one request. Pipeline activations and precomputed embeddings
        are unsupported by this token-ID entry point.
        """
        if intermediate_tensors is not None:
            raise ValueError("PP1 VllmModel does not accept pipeline activations")
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("VllmModel forward requires input_ids and inputs_embeds=None")
        from vllm.forward_context import get_forward_context

        metadata = get_forward_context().attn_metadata
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise ValueError("VllmModel forward requires one native attention metadata mapping")
            metadata = next((value for value in metadata.values() if value is not None), None)
        # TODO(jiangjiawei1103): Review and think about if we really need seq ctx input into gm.
        seq = engine_sequence_context(
            input_ids, positions, metadata, max_model_len=self.vllm_config.model_config.max_model_len, mrope=self._mrope
        )
        return self.body(input_ids=seq.input_ids, seq=seq)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return FP32 logits over the vocabulary."""
        logits = self.head(hidden_states)
        tp_group = self.head.tp_group
        if tp_group is None or tp_group.size() == 1:
            return logits
        # Each rank holds a padded vocabulary shard; gather before trimming the padding.
        return self.head.trim_to_vocab(gather_vocab(logits, tp_group))

    def start_weight_update(self) -> None:
        """Begin one native update using registered logical names.

        The native caller must stop generation before this call. A new start
        may replace a failed update; overlapping active updates are rejected.
        """
        if self._loaded_weights is not None and not self._weight_update_failed:
            raise ValueError("A weight update is already active")
        self._loaded_weights = set()
        self._weight_update_failed = False

    def finish_weight_update(self) -> None:
        """Finish only after every registered Parameter has been received.

        Failure leaves the update active and generation must remain stopped.
        Already copied weights are not rolled back.
        """
        if self._loaded_weights is None:
            raise ValueError("No weight update is active")
        if self._weight_update_failed:
            raise ValueError("Weight update failed; start a complete replacement update")
        missing = {name for name, parameter in self.named_parameters() if parameter not in self._loaded_weights}
        if missing:
            self._weight_update_failed = True
            raise ValueError(f"Weight update is missing parameters: {sorted(missing)}")
        self._loaded_weights = None

    @torch.no_grad()
    def _load_parameter_updates(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self._weight_update_failed:
            raise ValueError("Weight update failed; start a complete replacement update")
        loaded = self._loaded_weights
        assert loaded is not None
        tp_group = self.head.tp_group
        names = set()
        try:
            for logical_name, tensor in weights:
                try:
                    parameter = self.get_parameter(logical_name)
                except AttributeError as error:
                    raise ValueError(f"{logical_name}: logical name is not registered") from error
                expected = global_shape(self, logical_name, parameter, tp_size=tp_group.size(), side="engine")
                if tensor.is_meta or tuple(tensor.shape) != expected or tensor.dtype != parameter.dtype:
                    raise ValueError(f"{logical_name}: update requires the full tensor shape and registered dtype")
                tensor = slice_weight(self, logical_name, tensor, tp_size=tp_group.size(), tp_rank=tp_group.rank(),
                                      side="engine")
                if parameter in loaded:
                    incoming = tensor.contiguous().reshape(-1).view(torch.uint8)
                    current = parameter.detach().to(device=tensor.device).contiguous().reshape(-1).view(torch.uint8)
                    if not torch.equal(incoming, current):
                        raise ValueError(f"{logical_name}: conflicting values for a shared Parameter")
                else:
                    parameter.copy_(tensor)
                loaded.add(parameter)
                names.add(logical_name)
        except BaseException:
            self._weight_update_failed = True
            raise
        return names

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HF weights, or logical names during a native update.

        The runtime supplies an iterator over the model's checkpoint weights.
        Weight copies completed before an error are not restored. Native updates
        receive full tensors in logical-name order with matching dtypes; coverage
        and tied values are checked across all chunks in that update.

        Returns:
            Loaded logical names qualified by ``body`` or ``head``. 
        """
        if self._loaded_weights is not None:
            return self._load_parameter_updates(weights)
        # HF mapping yields stage names (e.g., "layers.0.mixer.q"), but this model
        # registers body tensors under "body." (e.g., "body.layers.0.mixer.q").
        stage = nn.Module()
        stage._parameters, stage._buffers = self.body._parameters, self.body._buffers
        stage._modules = {**self.body._modules, "head": self.head}
        tp_group = self.head.tp_group
        logical_names = load_weights(stage, weights, hf_config=self.hf_config,
                                     tp_size=tp_group.size(), tp_rank=tp_group.rank(), side="engine")
        return {name if name.startswith("head.") else f"body.{name}" for name in logical_names}
