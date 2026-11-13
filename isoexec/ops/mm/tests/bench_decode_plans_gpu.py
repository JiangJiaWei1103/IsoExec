"""Measure only execution plans: GDN split and unchanged GEMM K loops at more persistent programs."""

import json
import statistics

import torch

from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm import mm_tiles as T


def timing(fn):
    for _ in range(3):fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn()
    samples=[]
    for _ in range(5):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(32):graph.replay()
        end.record();end.synchronize()
        samples.append(begin.elapsed_time(end)*1000/32)
    del graph,out
    return statistics.median(samples)


def gdn_plans():
    from isoexec.ops._testing import bitwise_equal
    from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import state_equal
    output=[]
    for n,hv in ((176,12),(192,12),(400,8),(416,8),(512,8)):
        torch.manual_seed(934)
        mapping=torch.arange(n+1,device='cuda',dtype=torch.int32)
        base=G.CprState.allocate_by_request(n+1,hv,n+1,mapping,'cuda')
        base.work.zero_()
        slots=torch.arange(1,n+1,device='cuda',dtype=torch.int32)
        q,k=(torch.randn(n,4,128,device='cuda',dtype=torch.bfloat16)*0.1 for _ in range(2))
        v=torch.randn(n,hv,128,device='cuda',dtype=torch.bfloat16)*0.1
        a,b=(torch.randn(n,hv,device='cuda',dtype=torch.bfloat16)*0.1 for _ in range(2))
        A,dt=torch.zeros(hv,device='cuda'),torch.zeros(hv,device='cuda')
        args=(q,k,v,a,b,A,dt)
        values={}
        for split in (1,2,4,8):
            ref=G.CprState(base.data.clone(),base.work.clone(),mapping)
            state=G.CprState(base.data.clone(),base.work.clone(),mapping)
            for _ in range(70):
                expected=G.decode(*args,ref,slots,split=1)
                actual=G.decode(*args,state,slots,split=split)
                assert bitwise_equal(actual,expected),(n,hv,split)
            assert state_equal(state,ref,list(range(1,n+1)))
            values[split]=timing(lambda args=args,state=state,slots=slots,split=split:G.decode(*args,state,slots,split=split))
            del ref,state
        row={'case':'GDN split','N':n,'hv':hv,'us':values,'bitwise':'passed'}
        output.append(row);print(json.dumps(row),flush=True)
        del base
    return output


def run_programs(a,b,config):
    cfg=dict(config);mult=cfg.pop('NUM_SMS_MULTIPLIER',1)
    m,k=a.shape;n=b.shape[1]
    c=torch.empty((m,n),device=a.device,dtype=a.dtype)
    sms=V.num_compute_units(a.device.index)*mult
    grid=(min(sms,((m+cfg['BLOCK_SIZE_M']-1)//cfg['BLOCK_SIZE_M'])*((n+cfg['BLOCK_SIZE_N']-1)//cfg['BLOCK_SIZE_N'])),)
    V.matmul_kernel_persistent[grid](a,b,c,None,m,n,k,*a.stride(),*b.stride(),*c.stride(),
        NUM_SMS=sms,A_LARGE=a.numel()>2**31,B_LARGE=b.numel()>2**31,C_LARGE=c.numel()>2**31,HAS_BIAS=False,**cfg)
    return c


def mm_plans():
    output=[]
    configs=[(32,64,4,4,1),(32,64,4,4,2),(32,64,4,4,3),
             (32,128,4,3,1),(32,128,4,3,2),(64,64,4,3,1),(64,64,4,3,2),
             (64,256,8,4,1),(64,256,4,3,1),(128,256,8,3,1)]
    for k,n,m in ((5120,4120,176),(5120,3584,176),(5120,8704,176),
                  (2048,3088,400),(2048,2304,400),(2048,256,400),
                  (5120,62080,176),(2048,62080,400)):
        torch.manual_seed(935)
        w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*0.05
        key=(k,n,w.dtype)
        current=T._DECODE_TILE_TABLE.get(key,T._STOCK_CFG[w.dtype])
        baseline={}
        for rows in (m,512):
            x=torch.randn(rows,k,device='cuda',dtype=w.dtype)*0.05
            baseline[rows]=timing(lambda x=x,w=w,current=current:T._run_tiled(x,w.t(),current))
        candidates=[]
        for bm,bn,warps,stages,mult in configs:
            cfg={'BLOCK_SIZE_M':bm,'BLOCK_SIZE_N':bn,'BLOCK_SIZE_K':64,'GROUP_SIZE_M':8,
                 'num_warps':warps,'num_stages':stages,'NUM_SMS_MULTIPLIER':mult}
            times={}
            for rows in (m,512):
                x=torch.randn(rows,k,device='cuda',dtype=w.dtype)*0.05
                got=run_programs(x,w.t(),cfg);ref=V.matmul_persistent(x,w.t())
                assert torch.equal(got.view(torch.uint8),ref.view(torch.uint8)),(key,rows,cfg)
                times[rows]=timing(lambda x=x,w=w,cfg=cfg:run_programs(x,w.t(),cfg))
            candidates.append({'cfg':cfg,'us':times})
        row={'case':'GEMM programs','M':m,'K':k,'N':n,'baseline_us':baseline,'candidates':candidates}
        output.append(row);print(json.dumps(row),flush=True)
        del w,x,got,ref
    return output


@torch.no_grad()
def main():
    result={'gpu':torch.cuda.get_device_name(),'gdn':gdn_plans(),'mm':mm_plans()}
    print('RESULT_JSON='+json.dumps(result),flush=True)


if __name__=='__main__':main()
