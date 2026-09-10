"""Fused attention RoPE for the engine: one Triton kernel per call, plus a cos/sin hoist.

Bitwise-equal to the stock rotate-half RoPE (`ops/rope/rope_reference.py`, the vendored mcore
function `rope.apply` binds as `eager`), whose multiply-add is a bf16 three-round chain.
Engine-only and inference-only.

HOW IT REACHES THE ENGINE: `runtimes/vllm/wrapper.engine_op_table` binds
`engine_rope_apply` on the OpTable, unconditionally. There is no process-global patch, no mark on
`freqs`, and no flag -- and, unlike a patch, the table binding moves `OpBinding.impl_id` too, which
is the string the fingerprint attests. The bridge-era route (a monkeypatch on
`rope_utils._apply_rotary_pos_emb_bshd` that fired only on a mark the bridge's `_PositionIndexedRoPE`
stamped) was deleted with the bridge model it needed; see the note above `engine_rope_apply`.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``rope.apply:fused``
    6 launches -> 1 + a cos/sin hoist (computed ONCE per forward off the ONE angle table
    ``SequenceContext.rope_freqs`` carries, and parked on ``SequenceContext.rope_cos_sin``).
    Bitwise-equal to eager (stock). ENGINE-ONLY via a mark on freqs
    from _PositionIndexedRoPE; refuses to install over the fp32 RoPE patch (different chain). Same rotate-half
    order as eager; negation is x*-1.0.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Pinned launch geometry; nothing in this tree autotunes.
_MB = 4  # rows (= tokens x heads) per program
_NUM_WARPS = 4

# Populated by `cos_sin_bshd`, read by `hoist_report`.
HOIST_STATS = {"calls": 0, "computes": 0}


@triton.jit
def _rope_kernel(
    t_ptr,
    cos_ptr,
    sin_ptr,
    o_ptr,
    n_rows,
    HB,
    H,
    st_s,
    st_b,
    st_h,
    D: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
    MB: tl.constexpr,
):
    """One fused pass over a ``[S, B, H, D]`` tensor: rotate the first ``R`` lanes, copy the rest.

    Addressed by explicit ``[S, B, H]`` strides; only the last dim must be unit stride, since qkv
    splits are not always fully contiguous. The output is contiguous.
    """
    # int64 row index: an int32 offset would silently wrap past 2^31 rather than faulting.
    rows = tl.program_id(0).to(tl.int64) * MB + tl.arange(0, MB)[:, None]
    d = tl.arange(0, BD)[None, :]
    rmask = rows < n_rows
    mask = rmask & (d < D)
    rot_mask = rmask & (d < R)

    # row -> (s, b, h). HB = B*H.
    s = rows // HB
    rem = rows % HB
    base = s * st_s + (rem // H) * st_b + (rem % H) * st_h
    x = tl.load(t_ptr + base + d, mask=mask, other=0)

    # `_rotate_half` as a fixed-distance gather: lane d takes lane d+R/2 negated for d < R/2,
    # lane d-R/2 as-is above.
    half: tl.constexpr = R // 2
    part = tl.where(d < half, d + half, d - half)
    xp = tl.load(t_ptr + base + part, mask=rot_mask, other=0)
    # Negation must be `* -1.0`, never `-x`: Triton lowers unary minus to `0.0 - x`, which gives
    # +0.0 where torch's neg gives -0.0, and that sign reaches the store.
    rot = tl.where(d < half, xp.to(tl.float32) * -1.0, xp.to(tl.float32))

    # `freqs` is [S, 1, 1, R]: one angle row per sequence position, broadcast over batch and heads.
    c = tl.load(cos_ptr + s * R + d, mask=rot_mask, other=0)
    sn = tl.load(sin_ptr + s * R + d, mask=rot_mask, other=0)

    # The three rounds: stock megatron writes `(t * cos_) + (rot * sin_)` as three bf16 elementwise
    # ops, each computing in fp32 and rounding once.
    dt = t_ptr.dtype.element_ty
    p1 = (x.to(tl.float32) * c.to(tl.float32)).to(dt)
    p2 = (rot * sn.to(tl.float32)).to(dt)  # `rot` is already fp32, exact for the bf16 value
    y = (p1.to(tl.float32) + p2.to(tl.float32)).to(dt)

    tl.store(o_ptr + rows * D + d, tl.where(d < R, y, x), mask=mask)


def fused_rope_bshd(t: torch.Tensor, cos_: torch.Tensor, sin_: torch.Tensor) -> torch.Tensor:
    """Bitwise-equal to stock ``_apply_rotary_pos_emb_bshd``'s tail, given hoisted ``cos_``/``sin_``.

    ``t`` is ``[S, B, H, D]`` with unit stride on the last dim only; ``cos_``/``sin_`` are
    ``[S, 1, 1, R]`` contiguous in ``t``'s dtype. Returns a contiguous ``[S, B, H, D]``.
    """
    S, B, H, D = t.shape
    R = cos_.shape[-1]
    if t.stride(-1) != 1 or not cos_.is_contiguous() or not sin_.is_contiguous():
        # Implicit unit/row strides: a violation would not fault, it would rotate wrong elements.
        raise RuntimeError(f"t last dim must be unit-stride and cos/sin contiguous, got {t.stride()} / {cos_.stride()}")
    if cos_.shape != sin_.shape or cos_.shape[0] != S or cos_.dtype != t.dtype:
        raise ValueError(f"cos/sin {tuple(cos_.shape)}/{cos_.dtype} do not match t {tuple(t.shape)}/{t.dtype}")
    if R % 2 or R > D:
        raise ValueError(f"rotary_dim {R} must be even and <= head_dim {D}")

    n_rows = S * B * H
    out = torch.empty(S, B, H, D, dtype=t.dtype, device=t.device)
    _rope_kernel[(triton.cdiv(n_rows, _MB),)](
        t,
        cos_,
        sin_,
        out,
        n_rows,
        B * H,
        H,
        t.stride(0),
        t.stride(1),
        t.stride(2),
        D=D,
        R=R,
        BD=triton.next_power_of_2(D),
        MB=_MB,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,  # load-bearing: FFMA contraction elides one product's down-cast
    )
    return out


def hoist_report() -> str:
    c, n = HOIST_STATS["computes"], HOIST_STATS["calls"]
    return f"cos/sin computed {c} time(s) over {n} rope call(s)" + (f" -- {n / max(c, 1):.1f}x hoist" if n else "")


# ======================================================================================================
# OpTable entry point: the unified engine binds `rope.apply`, it does not patch rope_utils
# ======================================================================================================
#
# `install_engine_fused_rope` / `revert_engine_fused_rope` USED TO LIVE ABOVE THIS LINE. They
# patched megatron's module-level `rope_utils._apply_rotary_pos_emb_bshd` and gated the swap on a
# mark stamped by the BRIDGE's `_PositionIndexedRoPE`, which no unified host constructs -- so on the
# unified path they had no reachable entry point at all. They were deleted under kernel-ownership
# §5.2 once THIS seam was wired (1505751): the engine's own OpTable, which needs no process-global
# patch, no mark and no flag, and -- unlike a patch -- moves `OpBinding.impl_id` too, which is the
# string the fingerprint attests. Engine-only holds by construction: only the vLLM wrapper builds
# that table. Deleting the installer therefore discarded no feature; the kernel it used to install
# is what this entry point installs, on every engine, unconditionally.

# The per-forward cos/sin ride the SequenceContext (`seq.rope_cos_sin`), like the angle table they
# are computed from. This module keeps NO state: there is no registry, no module-level entry and no
# attribute set on a tensor -- the earlier `_BSHD_CACHE_ATTR` memo, and the module-level weakref entry
# that briefly replaced it, were both hidden per-forward state, which design 00 section 2.2 puts on
# the context instead. `HOIST_STATS` below is a COUNTER, not a cache: nothing reads it to decide
# anything.


def _pair_fits(cos_: torch.Tensor, freqs: torch.Tensor, dtype: torch.dtype, rotary_dim: int) -> bool:
    """Does a carried ``(cos, sin)`` belong to THIS call? Host-side metadata only -- no kernel.

    The context is per forward and `common/rope.py::stack_rope_tables` refuses a model whose rows
    disagree on ``rotary_dim``, so within one forward these can only agree; the check is here so the
    field describes itself rather than relying on that argument holding forever.
    """
    return cos_.dtype == dtype and cos_.shape[0] == freqs.shape[0] and cos_.shape[-1] == rotary_dim


def cos_sin_bshd(freqs: torch.Tensor, dtype: torch.dtype, rotary_dim: int, mscale: float = 1.0, *, seq=None):
    """``cos``/``sin`` of megatron's ``[T, 1, 1, rotary_dim]`` emb, computed once per forward.

    Exactly stock's two expressions over ``get_emb``'s layout: ``cat((freqs, freqs), -1)`` widened
    to bshd, ``cos`` and ``sin`` in fp32, ``* mscale`` (kept even at 1.0 because eager emits it),
    then one round to ``dtype``. The hoist is a CSE, not a numerics change: every layer of a forward
    is handed the SAME angle table object (``SequenceContext.rope_freqs``) and so would recompute
    the identical cos/sin.

    ``seq`` is where the result lives: the first fused row of the forward fills ``seq.rope_cos_sin``
    and the rest read it. Called without a ``seq`` (a direct caller, a declined shape) it simply
    computes -- correct, just not hoisted. ``mscale != 1.0`` is not carried either: the pair alone
    does not record which mscale produced it, and nothing in this tree passes another value.
    """
    HOIST_STATS["calls"] += 1
    carry = seq is not None and mscale == 1.0
    if carry:
        pair = seq.rope_cos_sin
        if pair is not None and _pair_fits(pair[0], freqs, dtype, rotary_dim):
            return pair
    HOIST_STATS["computes"] += 1
    emb = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]  # RotaryEmbedding.get_emb layout
    cos_ = (torch.cos(emb) * mscale).to(dtype)
    sin_ = (torch.sin(emb) * mscale).to(dtype)
    if carry:
        seq.rope_cos_sin = (cos_, sin_)
    return cos_, sin_


def _table_eligible(t: torch.Tensor, freqs: torch.Tensor, style: str, rotary_dim: int) -> bool:
    return (
        style == "neox"  # the kernel's gather is rotate-half; interleaved is a different order
        and not torch.is_grad_enabled()  # the fused path records no autograd node
        and not t.requires_grad
        and t.is_cuda
        and t.dtype in (torch.bfloat16, torch.float16)
        and t.ndim == 3
        and t.stride(-1) == 1
        and freqs.ndim == 2
        and freqs.shape[0] == t.shape[0]
        and freqs.shape[-1] * 2 == rotary_dim
        and rotary_dim % 2 == 0
        and rotary_dim <= t.shape[-1]
    )


_TABLE_FALLBACK_LOGGED = False


def engine_rope_apply(eager_fn):
    """``rope.apply`` for the engine table: ``fused_rope_bshd`` + the cos/sin hoist, with ``eager_fn``
    (the reference oracle's vendored stock-mcore ``rope_reference.rope_apply_eager``) as the fallback.

    ``q``/``k`` arrive ``[T, heads, head_dim]``; stock's thd path is ``t.unsqueeze(1)`` into bshd
    with ``B = 1``, which is the same view this takes, so ``freqs`` broadcasts over heads exactly as
    it does eager-side.
    """

    def apply(q, k, freqs, *, style: str, rotary_dim: int, seq=None):
        if not (
            q.dtype == k.dtype
            and _table_eligible(q, freqs, style, rotary_dim)
            and _table_eligible(k, freqs, style, rotary_dim)
        ):
            global _TABLE_FALLBACK_LOGGED
            if not _TABLE_FALLBACK_LOGGED:
                _TABLE_FALLBACK_LOGGED = True
                print(
                    f"[ISOEXEC-ROPE] rope.apply: fused kernel DECLINED, running the eager twin "
                    f"(q={tuple(q.shape)}/{q.dtype} stride={q.stride()} freqs={tuple(freqs.shape)} "
                    f"style={style} rotary_dim={rotary_dim} grad={torch.is_grad_enabled()}). "
                    "Bitwise-identical, unfused.",
                    flush=True,
                )
            return eager_fn(q, k, freqs, style=style, rotary_dim=rotary_dim, seq=seq)
        cos_, sin_ = cos_sin_bshd(freqs, q.dtype, rotary_dim, seq=seq)
        q4 = fused_rope_bshd(q.unsqueeze(1), cos_, sin_).squeeze(1)
        k4 = fused_rope_bshd(k.unsqueeze(1), cos_, sin_).squeeze(1)
        return q4, k4

    return apply
