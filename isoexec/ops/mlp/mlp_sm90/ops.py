"""One launch for the existing BF16 SiLU, positive-zero add and multiply expression."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from isoexec.core.triton_nonftz import div_rn
from isoexec.ops.collectives.pik_bootstrap import ensure_pik
from isoexec.ops.mlp.eager import silu_mul_megatron

ensure_pik()
from pik.fastlaunch import launch_runtime


@triton.jit(do_not_specialize=['N'])
def _silu_mul(G, U, OUT, N:tl.int32, WIDTH:tl.constexpr,
              SG:tl.constexpr, SU:tl.constexpr, CONTIGUOUS:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    if CONTIGUOUS:
        gi,ui=i,i
    else:
        row,col=(i//WIDTH).to(tl.int64),i%WIDTH
        gi,ui=row*SG+col,row*SU+col
    g=tl.load(G+gi,i<N,other=0).to(tl.float32)
    u=tl.load(U+ui,i<N,other=0).to(tl.float32)
    s=div_rn(g,1.0+libdevice.exp(g*-1.0)).to(tl.bfloat16).to(tl.float32)
    # Keep u + positive zero, including the original signed-zero conversion.
    u=tl.inline_asm_elementwise('add.rn.f32 $0, $1, 0f00000000;', '=f,f',
                                [u], dtype=tl.float32, is_pure=True, pack=1).to(tl.bfloat16).to(tl.float32)
    p=tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;', '=f,f,f',
                                [s,u],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(OUT+i,p.to(tl.bfloat16),i<N)


def _forward(g,u):
    out=torch.empty(g.shape,dtype=g.dtype,device=g.device)
    n=g.numel()
    if n:
        contiguous=g.is_contiguous() and u.is_contiguous()
        width=g.shape[-1] if g.ndim else 1
        launch_runtime(_silu_mul,(triton.cdiv(n,1024),),g,u,out,n,width,
                       g.stride(0) if g.ndim==2 else width,
                       u.stride(0) if u.ndim==2 else width,contiguous,1024,
                       num_warps=4,enable_fp_fusion=False)
    return out


class _SiluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx,g,u):
        ctx.save_for_backward(g,u)
        return _forward(g,u)

    @staticmethod
    def backward(ctx,dy):
        g,u=ctx.saved_tensors
        dg=torch.ops.aten.silu_backward(dy*(u+0.0),g) if ctx.needs_input_grad[0] else None
        du=dy*torch.nn.functional.silu(g) if ctx.needs_input_grad[1] else None
        return dg,du


def silu_mul_fused(g,u):
    supported=(type(g) is torch.Tensor and type(u) is torch.Tensor and g.is_cuda and u.is_cuda
               and g.device==u.device and g.dtype==u.dtype==torch.bfloat16 and g.shape==u.shape
               and g.numel()<2**31
               and not g.is_neg() and not u.is_neg()
               and ((g.is_contiguous() and u.is_contiguous()) or
                    (g.ndim==2 and g.stride(1)==u.stride(1)==1)))
    if not supported:
        return silu_mul_megatron(g,u)
    if torch.is_grad_enabled() and (g.requires_grad or u.requires_grad):
        return _SiluMul.apply(g,u)
    return _forward(g,u)
