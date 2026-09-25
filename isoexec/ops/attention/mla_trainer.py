"""The trainer's ``attention.core.mla``, in both recipes ``resolve.core_mla_impl`` selects between.

``mla_core_absorbed`` is the recovered FA3 absorbed forward with the unabsorbed backward, moved
here verbatim from ``runtimes/eager/host.py`` (see ``ops/norms/eager.py`` for why); the two lines
that changed are function-local imports of sibling modules of this same family.

``mla_core_segtree`` is the SM90 deterministic kernel under ``mla_sm90/``. The two live in one
module because they answer one op id and a reader choosing between them should not have to find
them in two places -- but they are NOT interchangeable numerically, and ``spec.py`` records why
they carry no twin class.
"""

from __future__ import annotations

from .spec import FLASH_IMPL


def _packed_lens(seq):
    """The per-sequence lengths of a packed batch, as host ints."""
    cu = seq.cu_seqlens.tolist()
    return tuple(b - a for a, b in zip(cu, cu[1:]))


def mla_core_absorbed(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
    """Trainer binding to the recovered FA3 absorbed forward/unabsorbed backward."""
    from .mla_fa3 import flash_attn_paged
    from torch.nn.attention import varlen, activate_flash_attention_impl
    from .mla_absorbed import absorbed_mla
    activate_flash_attention_impl(FLASH_IMPL)
    # Trainer pack metadata is currently GPU-resident. This correctness-first
    # path synchronizes once per call; engine adapters bind their paged core.
    return absorbed_mla(q_nope, q_pe, c, k_pe, uk, uv, seq_lens=_packed_lens(seq), scale=scale,
                        flash_attn=flash_attn_paged, varlen_attn=varlen.varlen_attn)


def mla_core_segtree(seg_tokens: int):
    """Trainer binding to the SM90 deterministic absorbed kernel, at one fixed segment span.

    Returns a callable with ``mla_core_absorbed``'s signature so the two recipes are
    interchangeable AT THE CALL SITE and nowhere else: they are not twins, and the closure exists
    so that ``seg_tokens`` -- which the resolver has already validated and recorded as the impl's
    one declared input -- is fixed at resolution rather than passed per call. A segment span that
    could vary call to call would be a rounding schedule that varies call to call.
    """
    def core(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
        from .mla_sm90.ops import mla_sm90_attention

        return mla_sm90_attention(q_nope, q_pe, c, k_pe, uk, uv,
                                  seq_lens=_packed_lens(seq), scale=scale, seg_tokens=seg_tokens)

    core.seg_tokens = seg_tokens
    return core


__all__ = ["mla_core_absorbed", "mla_core_segtree"]
