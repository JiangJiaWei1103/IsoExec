"""Pinned released FA3 entry point for absorbed MLA, without a runtime import."""

from isoexec.ops.attention.fa3_dims import require_fa3_forward
from isoexec.ops.attention.spec import FA_VERSION, NUM_SPLITS


def flash_attn_paged(*, q, k, v, q_v, max_seqlen_q, cu_seqlens_q, max_seqlen_k,
                     seqused_k, block_table, softmax_scale, causal, window_size,
                     num_splits, fa_version):
    if fa_version != FA_VERSION or num_splits != NUM_SPLITS:
        raise ValueError("absorbed MLA requires FA3 num_splits=1")
    require_fa3_forward(q.shape[-1], v.shape[-1], where="absorbed MLA (FA3 paged forward)")
    from flash_attn_interface import flash_attn_with_kvcache
    return flash_attn_with_kvcache(q=q, k_cache=k, v_cache=v, qv=q_v,
        cache_seqlens=seqused_k, page_table=block_table, cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q, softmax_scale=softmax_scale, causal=causal,
        window_size=tuple(window_size), num_splits=NUM_SPLITS)
