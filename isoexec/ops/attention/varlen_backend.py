# Derived from torchtitan, torchtitan/experiments/rl/models/attention.py
# (https://github.com/pytorch/torchtitan), modified for IsoExec:
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Used under the BSD 3-Clause License reproduced in NOTICE.
"""vLLM CUSTOM attention backend: vLLM's FlashAttention cache layout and metadata, gqa_sm90's paged kernel.

The native model calls the kernel through ``runtimes/vllm/bindings.PagedAttentionBinding``; this
backend supplies the KV cache layout, the cache-update op and the metadata builder, and its own
``forward`` runs the same gqa_sm90 paged core (FA3, ``num_splits=1``) for any caller of vLLM's
``Attention.forward``.
"""

import torch
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from isoexec.ops.attention.paged_kv import split_paged_kv_cache


class PyTorchVarlenAttentionMetadataBuilder(FlashAttentionMetadataBuilder):
    """Reuse FlashAttention metadata while restricting CUDA graph capture to supported modes."""

    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH


@register_backend(AttentionBackendEnum.CUSTOM)
class PyTorchVarlenAttentionBackend(FlashAttentionBackend):
    """Inherit vLLM's cache-update and batch-invariance declarations so incompatible changes remain visible."""

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return PyTorchVarlenAttentionImpl

    @staticmethod
    def get_builder_cls():
        return PyTorchVarlenAttentionMetadataBuilder


class PyTorchVarlenAttentionImpl(FlashAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.out_transform = None  # no epilogue

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not yet supported for FlashAttentionImpl")

        # Re-read live per-layer metadata + kv_cache from forward context
        attn_metadata, _, kv_cache, _ = get_attention_context(layer.layer_name)
        if attn_metadata is None:
            return output.fill_(0)
        assert self.attn_type not in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER), (
            "Encoder-only attention not supported yet."
        )
        assert not self.kv_cache_dtype.startswith("fp8"), "FP8 KV cache not supported."
        assert not attn_metadata.use_cascade, "Cascade not supported yet."
        assert self.dcp_world_size == 1, "DCP not supported yet."
        assert self.alibi_slopes is None, "Alibi slopes not supported yet."
        if not attn_metadata.causal:
            raise RuntimeError("Non-causal attention not supported yet.")
        if self.sliding_window != (-1, -1):
            raise RuntimeError("sliding-window attention is outside gqa_sm90's (-1, 0) causal pin")

        key_cache, value_cache = split_paged_kv_cache(kv_cache, num_kv_heads=self.num_kv_heads,
                                                      head_size=self.head_size)
        from isoexec.ops._dispatch import backend_module

        n = attn_metadata.num_actual_tokens
        backend_module("gqa", "integration").paged_core(
            query[:n], key_cache, value_cache,
            cu_seqlens_q=attn_metadata.query_start_loc, seqused_k=attn_metadata.seq_lens,
            block_table=attn_metadata.block_table, max_seqlen_q=int(attn_metadata.max_query_len),
            max_seqlen_k=int(attn_metadata.max_seq_len), scale=self.scale, out=output[:n])
        return output
