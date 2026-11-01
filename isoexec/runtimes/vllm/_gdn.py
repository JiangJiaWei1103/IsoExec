"""Native vLLM GDN state backed by the selected CPR pool."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator, MambaStateShapeCalculator
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from isoexec.nn import GDN
from isoexec.ops import gdn

from . import gdn_engine_patch

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class GDNStateLayer(nn.Module, MambaBase):
    """Own a CPR pool with its tensors registered as non-persistent buffers.

    Construction borrows allocated GDN weights and registers the layer in the
    native forward context. The pool publishes allocated or replaced tensors
    through its registration callback. vLLM pages supply state slot IDs.
    """

    def __init__(self, module: GDN, *, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.cache_config = vllm_config.cache_config
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        context = vllm_config.compilation_config.static_forward_context
        if prefix in context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        self._pool = gdn.build_state_pool(
            max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
            chunk_size=int(gdn.fla_chunk_size()),
            on_alloc=self._register_pool_tensor,
            conv_weight=module.conv_w.squeeze(1), conv_bias=None,
            A_log=module.A_log, dt_bias=module.dt_bias,
            num_k_heads=module.key_heads_local, head_k_dim=module.key_head_dim,
            num_v_heads=module.value_heads_local, head_v_dim=module.value_head_dim,
            activation="silu", dtype=module.conv_w.dtype, device=module.conv_w.device,
        )
        context[prefix] = self

    def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer(name, tensor, persistent=False)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        """The native backend supplying this layer's GDN metadata."""
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the native page shapes for the pool's local geometry."""
        if gdn.gdn_cpr_min_pages():
            return gdn.GDN_CPR_MIN_STATE_SHAPES
        pool = self._pool
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            1, pool.num_k_heads, pool.num_v_heads, pool.head_k_dim, pool.head_v_dim,
            pool.conv_weight.shape[-1],
        )

    def get_state_dtype(self) -> tuple[torch.dtype, torch.dtype]:
        """Return native page dtypes using the current cache configuration."""
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self._pool.conv_weight.dtype,
            self.cache_config.mamba_cache_dtype, self.cache_config.mamba_ssm_cache_dtype,
        )

    @torch.no_grad()
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        alpha: torch.Tensor, beta: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
        cu_seqlens: torch.Tensor, *, conv_weight: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the pool with native metadata and the supplied current weights.

        Metadata-free profiling returns zeros. Native padding rows are zeroed.
        """
        del cu_seqlens, cu_seqlens_cpu  # Native metadata supplies the sequence boundaries.
        metadata = gdn_engine_patch.gdn_metadata(self.prefix)
        if metadata is None:
            return torch.zeros_like(v)
        self._pool.conv_weight = conv_weight.squeeze(1)
        self._pool.A_log, self._pool.dt_bias = A_log, dt_bias
        mixed = torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=-1)
        output = gdn_engine_patch.gdn_layer_core(self._pool, metadata, mixed, alpha, beta)
        if output.shape[0] == v.shape[0]:
            return output
        padded = torch.zeros_like(v)
        padded[:output.shape[0]].copy_(output)
        return padded
