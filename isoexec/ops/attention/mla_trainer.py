"""The trainer's ``attention.core.mla``: the recovered FA3 absorbed forward, unabsorbed backward.

Moved here verbatim from ``runtimes/eager/host.py``; see ``ops/norms/eager.py`` for why. The two
lines that changed are function-local imports of sibling modules of this same family.
"""

from __future__ import annotations

from .spec import FLASH_IMPL


def mla_core_absorbed(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
    """Trainer binding to the recovered FA3 absorbed forward/unabsorbed backward."""
    from .mla_fa3 import flash_attn_paged
    from torch.nn.attention import varlen, activate_flash_attention_impl
    from .mla_absorbed import absorbed_mla
    activate_flash_attention_impl(FLASH_IMPL)
    # Trainer pack metadata is currently GPU-resident. This correctness-first
    # path synchronizes once per call; engine adapters bind their paged core.
    cu = seq.cu_seqlens.tolist()
    lens = tuple(b - a for a, b in zip(cu, cu[1:]))
    return absorbed_mla(q_nope, q_pe, c, k_pe, uk, uv, seq_lens=lens, scale=scale,
                        flash_attn=flash_attn_paged, varlen_attn=varlen.varlen_attn)


__all__ = ["mla_core_absorbed"]
