"""Run attention against vLLM's paged KV cache."""

from __future__ import annotations

import torch

from isoexec.ops.attention.paged_kv import split_paged_kv_cache
from isoexec.runtimes.engine_ops import BindingError


class PagedAttentionBinding:
    """The engine's ``attention.core.gqa`` implementation over a native vLLM ``Attention`` layer."""

    impl_id = "torch_varlen_fa3_ns1_paged"
    #: Report material only: the impl declares no inputs, so none of this enters the digest.
    pins = {
        "kernel": "torch.nn.attention.varlen.varlen_attn_out",
        "backend": "CUSTOM",
        "window": "(-1, 0)",
    }

    @staticmethod
    def run(attn, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, out: torch.Tensor) -> None:
        """Write attention outputs using the native layer's current paged KV cache."""
        import torch.nn.attention.varlen as tv
        from torch.nn.attention import current_flash_attention_impl
        from vllm.model_executor.layers.attention.attention import (
            _encode_layer_name,
            get_attention_context,
            unified_kv_cache_update,
        )

        T = q.shape[0]
        query = q.reshape(T, attn.num_heads, attn.head_size)
        key = k.reshape(T, attn.num_kv_heads, attn.head_size)
        value = v.reshape(T, attn.num_kv_heads, attn.head_size_v)
        output = out.view(T, attn.num_heads, attn.head_size_v)
        if getattr(attn, "kv_sharing_target_layer_name", None) is not None:
            raise BindingError("cross-layer KV sharing is not supported by the native model")
        if getattr(attn, "calculate_kv_scales", False):
            raise BindingError("kv-scale calibration (fp8 KV) contradicts the bf16 kv_dtype pin (A36)")
        # 1. the KV-cache write, through vLLM's own seam (same op Attention.forward uses)
        if not attn.attn_backend.forward_includes_kv_cache_update:
            if attn.use_direct_call:
                unified_kv_cache_update(key, value, attn.layer_name)
            else:
                torch.ops.vllm.unified_kv_cache_update(key, value, _encode_layer_name(attn.layer_name))
        # 2. the trainer's kernel over the paged cache
        md, _layer, kv_cache, _slot = get_attention_context(attn.layer_name)
        if md is None:  # vLLM's metadata-less dummy run: shapes only
            output.zero_()
            return
        if current_flash_attention_impl() != "FA3":
            raise BindingError(f"torch flash impl is {current_flash_attention_impl()!r}; the pin is FA3")
        if not getattr(md, "causal", True) or getattr(md, "use_cascade", False):
            raise BindingError("non-causal / cascade attention is outside this binding")
        if str(getattr(attn, "kv_cache_dtype", "auto")).startswith("fp8"):
            raise BindingError("fp8 KV contradicts the bf16 kv_dtype pin (A36)")
        n = int(md.num_actual_tokens)
        key_cache, value_cache = split_paged_kv_cache(
            kv_cache,
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_size,
        )
        tv.varlen_attn_out(
            output[:n],
            query[:n],
            key_cache,
            value_cache,
            md.query_start_loc,
            None,
            int(md.max_query_len),
            int(md.max_seq_len),
            scale=float(attn.impl.scale),
            window_size=(-1, 0),
            enable_gqa=attn.num_heads > attn.num_kv_heads,
            seqused_k=md.seq_lens,
            block_table=md.block_table,
            num_splits=1,
        )
        if n < T:
            output[n:].zero_()


__all__ = ["PagedAttentionBinding"]
