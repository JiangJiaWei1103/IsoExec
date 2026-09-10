"""Fold the residual add into the adjacent zero-centred RMSNorm.

At every Megatron TransformerLayer boundary a bf16 residual add materialises a full ``[T, H]``
tensor that the following RMSNorm reads straight back. This kernel does both in one pass: it writes
the added residual stream (the next layer needs it) and, reading the add result from registers,
writes the norm output -- saving one full read pass per site.

BIT-EQUAL BY COMPOSITION. The add is reproduced exactly as ATen's ``CUDAFunctor_add`` (promote both
bf16 operands to fp32, add, round once to bf16), and the norm then re-promotes that bf16 value to
fp32, which is lossless, and runs the same reduction tree as the standalone fused RMSNorm. No
intermediate round is skipped: the add's bf16 round happens in-kernel exactly where eager performs
it, so reading the result from registers rather than DRAM cannot move a bit.

THE REDUCTION TILE IS THE BITWISE CONTRACT, inherited from ``fused_outnorm``. ``F.rms_norm`` reaches
torch's vendored quack kernel whose ``threads_per_row`` is chosen from N alone, fixing the fp32
reduction tree; ``_tile_for`` gives each row exactly that many threads, and depends on width only,
never on row count. ``enable_fp_fusion=False`` and the ``tl.rsqrt`` rstd come from the same contract.

Wrapped in an autograd.Function: fused Triton forward, reference-composition backward (the eager
add+norm recomputed under ``enable_grad``), so trainer grads match eager by construction.
Configurations this kernel does not own -- fp32 residual connections, nonzero hidden dropout, a
bias, or N above the quack ladder's maximum -- fall back to eager at the caller.

THIS KERNEL HAS NO CALLER TODAY, AND THAT IS RECORDED HERE RATHER THAN FIXED BY DELETION
(kernel-ownership.md §5.2, 2026-09-04). What was deleted is the INSTALLER half: ``install`` rebound
``TransformerLayer._forward_attention`` / ``_forward_mlp``, and ``_ix_forward_attention`` /
``_ix_forward_mlp`` / ``_decoder_only_fusable`` / ``_DeferredAdd`` were written against mcore
``TransformerLayer`` internals -- ``IdentityOp``, ``pre_cross_attn_layernorm``, ``self_attn_bda``,
``mlp_bda``, ``make_viewless_tensor``. The unified model builds no ``TransformerLayer``
(``runtimes/megatron/host.py`` wraps the unified ``Stack`` in a ``MegatronModule`` and takes
only free functions from mcore), so the rebind matched nothing, and its only caller was
``moe_batch_invariant.enable_moe_deterministic_ops``, which had none of its own.

THE FLAG IS THE REASON THE KERNEL STAYS. ``ISOEXEC_FUSED_ADD_NORM=1`` is exported by BOTH
production launchers and set in ``runtimes/eager/host.py``'s ``TRAINER_ENV``. That is the exact
signature of ``install_mm_tiles`` (§20.5) -- a measured feature that was UNWIRED rather than dead --
so the kernel and its GPU gate are kept rather than discarded with the patch. The difference from
mm_tiles, and the reason this is NOT a regression to repair in a deletion step: mm_tiles had a live
consumer and a registry clause (``output_tiles_shape_keyed``) it was failing to honour, whereas the
consumer here was mcore's ``TransformerLayer``, and ``ops/residual/_register.py`` says the unified
seam's fused span is still RESERVED -- "``residual.add.attn`` and ``residual.add.mlp`` are the S=1
seam's two adds, split so a FUTURE fused add+RMSNorm span owns exactly its stages". There is nothing
to re-attach to yet.

TO WIRE IT: give ``residual.add.{attn,mlp}`` a fused ImplSpec that spans both stages, bind it in the
op table, and gate it against the eager pair -- not by re-adding a class rebind. Until then the flag
is inert and reads as enabled in the flag census, which the status note records as a follow-up.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``norms.rms.pre_attn:fused``
    3 launches -> 1, bitwise-equal to eager_zero_centered. ENGINE-ONLY: installed per-INSTANCE via
    install_engine_fused_norms (never on the class), so the trainer keeps eager. `1.0 + weight` is formed IN
    REGISTERS from the live parameter -- NO cached gamma, so nothing can go stale across a weight sync or a
    CUDA-graph replay. rsqrt-multiply-vs-divide: tl.rsqrt matches, libdevice.rsqrt_rn and 1/sqrt do not.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

# quack's ladder -- the fp32 reduction order, hence the bitwise contract. Duplicated from
# fused_outnorm.py so this file stands alone.
_THREADS_PER_ROW_LADDER = ((64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128))
_MAX_N = 16384


def _threads_per_row(N: int) -> int:
    for limit, t in _THREADS_PER_ROW_LADDER:
        if N <= limit:
            return t
    return 256


def _tile_for(N: int) -> tuple[int, int]:
    """``(rows_per_program, num_warps)`` giving each row exactly quack's ``threads_per_row``."""
    tpr = _threads_per_row(N)
    if tpr <= 32:
        return 32 // tpr, 1
    return 1, tpr // 32


# =================================================================================================
# Fused kernel: added = bf16(residual + x); normed = rms(added) rounded bf16, then * (1 + w) bf16.
# Two stores (residual stream + norm output); ONE read of x + ONE read of residual.
# =================================================================================================
@triton.jit
def _gamma(w_ptr, c, N: tl.constexpr):
    """``1.0 + weight`` in registers from the LIVE parameter (K2a). Rounds to bf16 -- eager forms
    ``1.0 + self.weight`` as a bf16 tensor (fp32 opmath, one round) before multiplying."""
    w = tl.load(w_ptr + c, mask=c < N, other=0.0).to(tl.float32)
    return (1.0 + w).to(w_ptr.dtype.element_ty).to(tl.float32)


@triton.jit
def _add_rms_gamma_kernel(
    x_ptr,  # attn_out / mlp_out  (bda's x_with_bias[0])
    res_ptr,  # residual
    gam_ptr,  # the norm's raw zero-centred weight
    added_ptr,  # OUT: residual stream (= bf16(residual + x)) -- next layer needs it
    o_ptr,  # OUT: normed = rms(added) * (1 + w)
    M,
    eps,
    N: tl.constexpr,
    BN: tl.constexpr,
    MB: tl.constexpr,
):
    # int64 row index -- `rows * N` byte-offset multiply wraps at 2^31 in int32 and reads the wrong
    # rows without faulting (isoexec-bmm-int32-overflow). Free insurance at our shapes.
    rows = tl.program_id(0).to(tl.int64) * MB + tl.arange(0, MB)[:, None]
    c = tl.arange(0, BN)[None, :]
    rmask = rows < M
    mask = rmask & (c < N)

    x = tl.load(x_ptr + rows * N + c, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + rows * N + c, mask=mask, other=0.0).to(tl.float32)
    # Down-cast 1 -- the residual add, exactly ATen's CUDAFunctor_add: fp32 opmath, one round.
    added = (x + r).to(added_ptr.dtype.element_ty)
    tl.store(added_ptr + rows * N + c, added, mask=mask)

    # Re-promote the stored bf16 to fp32 (exact) so the reduction sees the identical bytes the norm
    # would have read back from DRAM.
    h = added.to(tl.float32)
    s = tl.sum(h * h, 1)[:, None]
    # tl.rsqrt is rsqrt.approx.f32, matching quack fastmath. Its argument is at least eps, far above
    # the subnormal boundary.
    rstd = tl.rsqrt(s / N + eps)
    nb = (h * rstd).to(o_ptr.dtype.element_ty)  # down-cast 2: F.rms_norm output is bf16 pre-gamma
    gam = _gamma(gam_ptr, c, N)
    # Down-cast 3: bf16 elementwise multiply, fp32 opmath, one round at the store.
    tl.store(o_ptr + rows * N + c, (nb.to(tl.float32) * gam).to(o_ptr.dtype.element_ty), mask=mask)


def fused_add_rms_norm_gamma(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-equal to ``h = residual + x; (h, F.rms_norm(h,(N,),None,eps) * (1.0 + weight))``.

    ``weight`` is the raw zero-centred parameter; the ``1.0 +`` happens in registers, so there is no
    cached gamma to go stale across a weight sync.
    """
    assert residual.dtype == torch.bfloat16, "specialised to a bf16 residual stream"
    assert x.dtype == torch.bfloat16, "shipped bda path is all-bf16 (bias=None, dropout=0)"
    N = weight.shape[-1]
    assert N == x.shape[-1] == residual.shape[-1] and N <= _MAX_N
    xc = x.contiguous()
    rc = residual.contiguous()
    wc = weight.contiguous()
    x2 = xc.reshape(-1, N)
    r2 = rc.reshape(-1, N)
    M = x2.shape[0]
    added = torch.empty_like(x2)
    out = torch.empty_like(x2)
    mb, nw = _tile_for(N)
    _add_rms_gamma_kernel[(triton.cdiv(M, mb),)](
        x2,
        r2,
        wc,
        added,
        out,
        M,
        eps,
        N=N,
        BN=triton.next_power_of_2(N),
        MB=mb,
        num_warps=nw,
        enable_fp_fusion=False,  # FFMA contraction gives addcmul, not eager
    )
    return added.view_as(x), out.view_as(x)


# Fused Triton forward, reference-composition backward: the backward carries no bitwise constraint,
# so it recomputes the eager add+norm under enable_grad and differentiates that.
class _FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        added, normed = fused_add_rms_norm_gamma(x, residual, weight, eps)
        ctx.save_for_backward(x, residual, weight)
        ctx.eps = eps
        return added, normed

    @staticmethod
    def backward(ctx, grad_added, grad_normed):
        x, residual, weight = ctx.saved_tensors
        N = weight.shape[-1]
        with torch.enable_grad():
            xd = x.detach().requires_grad_(x.requires_grad)
            rd = residual.detach().requires_grad_(residual.requires_grad)
            wd = weight.detach().requires_grad_(weight.requires_grad)
            added = rd + xd  # matches the training-mode out-of-place bias-dropout-add
            normed = torch.nn.functional.rms_norm(added, (N,), None, ctx.eps) * (1.0 + wd)
        inputs = [t for t in (xd, rd, wd)]
        needs = [xd.requires_grad, rd.requires_grad, wd.requires_grad]
        wanted = [t for t, n in zip(inputs, needs) if n]
        grads = (
            torch.autograd.grad(
                (added, normed),
                wanted,
                grad_outputs=(grad_added, grad_normed),
                retain_graph=False,
                allow_unused=True,
            )
            if wanted
            else ()
        )
        it = iter(grads)
        gx = next(it) if needs[0] else None
        gr = next(it) if needs[1] else None
        gw = next(it) if needs[2] else None
        return gx, gr, gw, None


def fused_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Autograd-tracked drop-in. Returns ``(added_residual_stream, normed)``."""
    return _FusedAddRMSNorm.apply(x, residual, weight, eps)


# Widths where the norm half is proven bit-equal to eager. The kernel always matches the standalone
# fused RMSNorm, but that ladder mispredicts quack's config at a few widths (3072/5120/6144), where a
# handful of elements per ten million diverge from eager -- enough to move trainer bits. Any width
# not on this list falls back; extend it only with a per-width bit gate.
_BIT_EQUAL_PROVEN_WIDTHS = frozenset({2048})


def can_fuse(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    hidden_dropout: float,
    fp32_residual_connection: bool,
) -> bool:
    return (
        bias is None
        and hidden_dropout == 0.0
        and not fp32_residual_connection
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape[-1] == x.shape[-1] == residual.shape[-1]
        and weight.shape[-1] in _BIT_EQUAL_PROVEN_WIDTHS
    )
