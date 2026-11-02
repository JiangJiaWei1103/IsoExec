"""Megatron native runtime model built from an IsoExec stage definition.

``MegatronModel`` interface:
- owns an isolated executable FX GraphModule
- binds trainer ops
- materializes states (allocating parameters/buffers, loading weights)
- exposes the native Megatron model interface
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from megatron.core.enums import ModelType
from megatron.core.transformer.module import MegatronModule

from isoexec.model.realization.graph import clone_graph_module
from isoexec.model.realization.storage import allocate_tensors
from isoexec.model.realization.tp import set_head_output_shape, set_local_dims, shard_parameter_shapes
from isoexec.model.realization.weights import load_weights
from isoexec.model.v2.partition import StageDefinition
from isoexec.nn import Attention, LMHead

from ._binding import bind_trainer_ops, set_tensor_parallel_attributes
from ._inputs import packed_sequence_context

if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from transformers import PretrainedConfig


class MegatronModel(MegatronModule):
    """An isolated PP1 Megatron native runtime model with allocated TP-local state.

    Construction clones ``definition.module`` and preserves local parameter
    ties, logical names, tensor dtypes, and module training modes. Parameters
    and meta buffers remain uninitialized until weight loading.

    The caller must call ``install_trainer_kernels`` in the current worker
    process before constructing this model.

    Args:
        definition: Local stage definition containing the source graph.
        hf_config: Root HF configuration for weight conversion.
        config: Megatron configuration requiring PP/CP/EP sizes of one, a TP
            size matching ``pg_collection.tp``, BF16 parameters, SP disabled,
            and CUDA graphs disabled.
        pg_collection: Process groups with a native TP group and a single-rank
            PP group.

    Attributes:
        graph_module: FX graph module owning local computation and registered
            model states.
    """

    # Megatron schedule reads model_type even for PP1; GPTModel also sets it:
    # https://github.com/NVIDIA/Megatron-LM/blob/3249e400/megatron/core/models/gpt/gpt_model.py#L185
    model_type = ModelType.encoder_or_decoder

    def __init__(
        self,
        definition: StageDefinition,
        *,
        hf_config: PretrainedConfig,
        config: TransformerConfig,
        pg_collection: ProcessGroupCollection,
    ) -> None:
        for name in (
            "pipeline_model_parallel_size",
            "context_parallel_size",
            "expert_model_parallel_size",
        ):
            if getattr(config, name) != 1:
                raise ValueError(f"MegatronModel construction currently requires {name}=1")
        if not config.bf16 or config.params_dtype != torch.bfloat16:
            raise ValueError("MegatronModel construction requires BF16 parameters")
        if config.sequence_parallel or config.cuda_graph_impl != "none":
            raise ValueError("MegatronModel construction requires SP off and cuda_graph_impl='none'")
        if pg_collection.pp.size() != 1:
            raise ValueError("MegatronModel construction requires a single-rank pp group")
        if pg_collection.tp.size() != config.tensor_model_parallel_size:
            raise ValueError("MegatronModel construction requires matching TP config and group size")
        if any(not parameter.is_meta for parameter in definition.module.parameters()):
            raise ValueError("MegatronModel construction requires meta parameters")

        super().__init__(config)
        self.hf_config = hf_config
        self.pg_collection = pg_collection

        # StageDefinition.module must remain read-only.
        self.graph_module = clone_graph_module(definition.module)
        tp_size = pg_collection.tp.size()
        shard_parameter_shapes(self.graph_module, tp_size=tp_size, side="trainer")
        set_local_dims(self.graph_module, tp_size=tp_size)
        set_head_output_shape(self.graph_module)
        # TODO(jiangjiawei1103): Review binding details.
        bind_trainer_ops(self.graph_module, tp_group=pg_collection.tp)
        # TODO(jiangjiawei1103): DDP/optimizer setup must collect registered Parameters after all
        # construction-time parameter changes.
        allocate_tensors(self.graph_module, device=torch.device("cuda", torch.cuda.current_device()))
        if tp_size > 1:
            set_tensor_parallel_attributes(self.graph_module)
        self.training = self.graph_module.training
        self._shared_parameter_name = definition.pp_shared_parameter
        if self._shared_parameter_name is None:
            # Capture guarantees one terminal LMHead call; PP1 can resolve
            # the local embedding/head tie from that head.
            for node in self.graph_module.graph.nodes:
                if node.op != "call_module":
                    continue
                head = self.graph_module.get_submodule(str(node.target))
                if isinstance(head, LMHead):
                    if head.tied:
                        self._shared_parameter_name = f"{node.target}.weight"
                    break
        self._mrope = any(
            isinstance(module, Attention) and module.mrope_section is not None for module in self.graph_module.modules()
        )

    def set_input_tensor(self, input_tensor: torch.Tensor | list[torch.Tensor | None] | None) -> None:
        """Set input tensor instead of forward()'s input.

        Accept only ``None`` or ``[None]`` as the PP1 input.

        For details, please see:
        https://github.com/NVIDIA/Megatron-LM/blob/aa7a2f34/megatron/core/transformer/transformer_block.py#L480-L488
        """
        if isinstance(input_tensor, list):
            if len(input_tensor) != 1:
                raise ValueError("MegatronModel expects exactly one pipeline input")
            input_tensor = input_tensor[0]
        if input_tensor is not None:
            raise ValueError("PP1 MegatronModel does not accept a pipeline activation")

    @property
    def share_embeddings_and_output_weights(self) -> bool:
        """Whether the input embedding and LM head weights are tied."""
        return self._shared_parameter_name is not None

    def shared_embedding_or_output_weight(self) -> torch.nn.Parameter | None:
        """Return the current registered shared embedding/head weight."""
        if self._shared_parameter_name is None:
            return None
        return self.graph_module.get_parameter(self._shared_parameter_name)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        *,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> torch.Tensor:
        """Compute and return logits for tokens packed into one row.

        Args:
            input_ids: Token IDs shaped ``[1, T]``, where T is the total number
                of tokens in the pack.
            position_ids: Optional token positions. Positions restart at zero
                for each sequence if omitted.

        Returns:
            FP32 logits shaped ``[1, T, vocab]`` without vocabulary padding at
            TP1, or this rank's vocabulary shard with padding masked to -inf.
        """
        if input_ids is None or packed_seq_params is None or packed_seq_params.qkv_format != "thd":
            raise ValueError("MegatronModel requires input_ids and PackedSeqParams(qkv_format='thd')")
        if attention_mask is not None:
            raise ValueError("Packed MegatronModel requires attention_mask=None")
        if packed_seq_params.local_cp_size not in (None, 1) or packed_seq_params.cp_group is not None:
            raise ValueError("MegatronModel currently requires context parallelism off")
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        cu_kv = packed_seq_params.cu_seqlens_kv_padded
        if cu_kv is None:
            cu_kv = packed_seq_params.cu_seqlens_kv
        if cu is None or cu_kv is None or (cu_kv is not cu and not torch.equal(cu_kv, cu)):
            raise ValueError("MegatronModel requires matching self-attention q and kv boundaries")
        # TODO(jiangjiawei1103): Review and think about if we really need seq ctx input into gm.
        seq = packed_sequence_context(
            input_ids,
            position_ids,
            cu,
            max_q=packed_seq_params.max_seqlen_q,
            max_kv=packed_seq_params.max_seqlen_kv,
            mrope=self._mrope,
        )
        return self.graph_module(input_ids=seq.input_ids, seq=seq).unsqueeze(0)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HF weights into the registered tensors.

        The runtime supplies an iterator over the model's checkpoint weights.
        Weight copies completed before an error are not restored.

        Returns:
            Loaded logical names qualified by ``graph_module``.
        """
        tp = self.pg_collection.tp
        logical_names = load_weights(self.graph_module, weights, hf_config=self.hf_config,
                                     tp_size=tp.size(), tp_rank=tp.rank(), side="trainer")
        return {f"graph_module.{name}" for name in logical_names}
