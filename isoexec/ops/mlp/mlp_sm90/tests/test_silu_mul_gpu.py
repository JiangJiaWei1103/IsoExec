"""Compare the fused operation with all three original BF16 rounding boundaries."""

import json

import pytest
import torch

from isoexec.ops.mlp.eager import silu_mul_megatron
from isoexec.ops.mlp.mlp_sm90.ops import silu_mul_fused

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')


def same(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def test_every_bf16_gate_up_pair():
    chunk=1<<24
    index=torch.arange(chunk,device='cuda',dtype=torch.int32)
    up=(index&0xffff).to(torch.int16).view(torch.bfloat16)
    with torch.no_grad():
        for high in range(256):
            gate=((index>>16)+high*256).to(torch.int16).view(torch.bfloat16)
            same(silu_mul_fused(gate,up),silu_mul_megatron(gate,up))
    print(json.dumps({'bf16_gate_up_pairs':2**32,'bitwise':'passed'}),flush=True)


@pytest.mark.parametrize('rows,width',[(1,4352),(7,4352),(176,4352),(512,4352),(31,131)])
@pytest.mark.parametrize('packed',[False,True])
def test_shapes_gradients_and_graph(rows,width,packed):
    torch.manual_seed(91)
    if packed:
        data=torch.randn(rows,2*width,device='cuda',dtype=torch.bfloat16)
        g,u=data[:,:width],data[:,width:]
    else:
        g,u=(torch.randn(rows,width,device='cuda',dtype=torch.bfloat16) for _ in range(2))
    same(silu_mul_fused(g,u),silu_mul_megatron(g,u))
    a,b=(x.detach().requires_grad_() for x in (g,u))
    r,s=(x.detach().requires_grad_() for x in (g,u))
    dy=torch.randn_like(g)
    got=silu_mul_fused(a,b);ref=silu_mul_megatron(r,s)
    for x,y in zip(torch.autograd.grad(got,(a,b),dy),torch.autograd.grad(ref,(r,s),dy)):
        same(x,y)
    with torch.no_grad():
        for _ in range(2):silu_mul_fused(g,u)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=silu_mul_fused(g,u)
        for _ in range(3):
            g.normal_();u.normal_();graph.replay();same(out,silu_mul_megatron(g,u))


def test_fallbacks_keep_broadcast_and_nonunit_stride():
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        g=torch.randn(17,262,device='cuda',dtype=dtype)[:,::2]
        u=torch.randn_like(g)
        same(silu_mul_fused(g,u),silu_mul_megatron(g,u))
        same(silu_mul_fused(g,u[0]),silu_mul_megatron(g,u[0]))
    g=torch.randn(17,131,device='cuda',dtype=torch.bfloat16)
    u=torch._neg_view(g)
    same(silu_mul_fused(g,u),silu_mul_megatron(g,u))
