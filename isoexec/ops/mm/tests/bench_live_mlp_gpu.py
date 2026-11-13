"""Measure the two actually executed TP4 projections, alternating weights beyond L2."""
import json
import sys
from functools import partial

import torch

from isoexec.ops.mlp.eager import silu_mul_megatron
from isoexec.ops.mlp.mlp_sm90.ops import silu_mul_fused
from isoexec.ops.mm import mm_tiles as T


def timing(fn):
    for _ in range(3):fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn()
    samples=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(16):graph.replay()
        b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/16)
    del graph,out
    return sorted(samples)[1]


def pair(x,gate,up,cfg,activation):
    return activation(T._run_tiled(x,gate.t(),cfg),T._run_tiled(x,up.t(),cfg))


def packed_pair(x,w,cfg,width):
    gu=T._run_tiled(x,w.t(),cfg)
    return silu_mul_fused(gu[:,:width],gu[:,width:])


@torch.no_grad()
def main(prefill_only=False):
    torch.manual_seed(730)
    h,i=5120,4352
    w=torch.randn(2*i,h,device='cuda',dtype=torch.bfloat16)*.05
    gate,up=w[:i],w[i:]
    configs=[(64,64,4,3),(64,128,4,4),(64,256,4,3),(64,256,8,4),
             (128,128,8,3),(128,256,8,3),(32,128,4,3),(32,256,4,3)]
    if prefill_only:
        configs=[(64,128,4,4),(64,256,8,4),(128,128,4,3),(128,256,8,3),(128,256,4,3)]
    result=[]
    for rows in ((2048,8192,32768) if prefill_only else (1,64,176,220,512,700)):
        x=torch.randn(rows,h,device='cuda',dtype=w.dtype)*.05
        baseline=partial(pair,x,gate,up,T._STOCK_CFG[w.dtype],silu_mul_megatron)
        expected=baseline()
        before=timing(baseline)
        candidates=[]
        for bm,bn,nw,ns in configs:
            cfg={'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'BLOCK_SIZE_K':64,'GROUP_SIZE_M':8,'num_warps':nw,'num_stages':ns}
            fn=partial(pair,x,gate,up,cfg,silu_mul_fused)
            got=fn()
            assert torch.equal(got.view(torch.uint8),expected.view(torch.uint8)),(rows,cfg)
            candidates.append({'cfg':cfg,'us':timing(fn)})
        fused_activation_only=partial(pair,x,gate,up,T._STOCK_CFG[w.dtype],silu_mul_fused)
        packed_us=None
        if not prefill_only:
            packed_cfg=T._DECODE_TILE_TABLE[(h,2*i,w.dtype)]
            packed=partial(packed_pair,x,w,packed_cfg,i)
            got=packed()
            assert torch.equal(got.view(torch.uint8),expected.view(torch.uint8))
            packed_us=timing(packed)
        row={'M':rows,'K':h,'N_each':i,'before_us':before,
             'activation_only_us':timing(fused_activation_only),'candidates':candidates,
             'packed_us':packed_us,'bitwise':'passed'}
        result.append(row);print(json.dumps(row),flush=True)
    print('RESULT_JSON='+json.dumps(result),flush=True)


if __name__=='__main__':main(prefill_only='--prefill-only' in sys.argv)
