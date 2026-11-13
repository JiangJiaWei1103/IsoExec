"""Compare existing expert kernels selected by padded capacity versus live row count, off the serving path."""
import json
from functools import partial

import torch

from isoexec.ops.moe.carriers import RoutingResult
from isoexec.ops.moe.moe_sm90 import ops
from isoexec.ops.moe.moe_sm90.integration import expert_mlp


@torch.no_grad()
def check_tile_rows():
    """Changing only the row tiles preserves FC1/FC2, including skewed counts."""
    checked = 0
    for dtype in (torch.bfloat16, torch.float16):
        for hidden, inter, live, capacity in ((128,128,129,513),(768,768,257,385),(128,512,73,257)):
            x=torch.randn(capacity,hidden,device='cuda',dtype=dtype)*0.1
            w1=torch.randn(3,2*inter,hidden,device='cuda',dtype=dtype)*0.02
            w2=torch.randn(3,97,inter,device='cuda',dtype=dtype)*0.02
            for counts_list in ((17,0,live-17),(live,0,0),(0,0,0)):
                counts=torch.tensor(counts_list,device='cuda',dtype=torch.int32)
                active=sum(counts_list)
                default=ops.make_plan_from_counts(counts,capacity)
                p=torch.rand(capacity,device='cuda')
                h=ops.fc1_glu(x,w1,default,p)
                expected={leaves:ops.fc2(h,w2,default,leaves=leaves) for leaves in (1,8)}
                for tile_rows in (16,64,128):
                    plan=ops.make_plan_from_counts(counts,capacity,tile_rows=tile_rows)
                    assert plan.total.item() <= plan.tiles.shape[0]
                    hh=ops.fc1_glu(x,w1,plan,p)
                    assert torch.equal(h[:active].view(torch.uint8),hh[:active].view(torch.uint8))
                    for leaves in (1,8):
                        y=ops.fc2(hh,w2,plan,leaves=leaves)
                        assert torch.equal(expected[leaves][:active].view(torch.uint8),y[:active].view(torch.uint8))
                    checked+=1
    print(json.dumps({'tile_rows_cases':checked,'bitwise':'passed'}),flush=True)


def timing(fn):
    for _ in range(3):fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn()
    samples=[]
    for _ in range(5):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(32):graph.replay()
        b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/32)
    del graph,out
    return sorted(samples)[2]


@torch.no_grad()
def check_padded_routes():
    from triton.runtime.jit import JITFunction

    from isoexec.ops.moe.moe_sm90 import padded_routes

    def reference(ids):
        ids=ids.long();valid=ids>=0
        permutation=torch.argsort(torch.where(valid,ids,64),stable=True)
        counts=torch.zeros(64,device='cuda',dtype=torch.int32)
        counts.scatter_add_(0,ids.clamp_min(0),valid.to(torch.int32))
        return ops.make_plan_from_counts(counts,ids.numel(),tile_rows=16),permutation

    ids=torch.zeros((1,2),device='cuda',dtype=torch.int32)[:,0]
    padded_routes.make_plan(ids,64,tile_rows=16)
    original=JITFunction._do_compile
    compiles=[]

    def record(kernel,*args,**kwargs):
        compiles.append(kernel.__name__)
        return original(kernel,*args,**kwargs)

    checked=0
    JITFunction._do_compile=record
    try:
        for n in (7,32,511,800,3200,4000,6400,8192):
            for mode in ('random','skew','empty'):
                ids=torch.randint(-1,64,(n,2),device='cuda',dtype=torch.int32)[:,0]
                if mode=='skew':ids.zero_()
                if mode=='empty':ids.fill_(-1)
                actual,permutation=padded_routes.make_plan(ids,64,tile_rows=16)
                expected,expected_permutation=reference(ids)
                assert torch.equal(permutation,expected_permutation)
                assert torch.equal(actual.offsets,expected.offsets)
                assert torch.equal(actual.total,expected.total)
                total=actual.total.item()
                assert torch.equal(actual.tiles[:total],expected.tiles[:total])
                checked+=1
        assert not compiles,compiles
    finally:
        JITFunction._do_compile=original
    ids=torch.randint(-1,64,(3200,2),device='cuda',dtype=torch.int32)[:,0]
    print(json.dumps({'padded_routes_cases':checked,'unexpected_compiles':len(compiles),
                      'torch_us':timing(partial(reference,ids)),
                      'integer_us':timing(partial(padded_routes.make_plan,ids,64,tile_rows=16)),
                      'bitwise':'passed'}),flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(995)
    check_tile_rows()
    check_padded_routes()
    hidden,intermediate,experts=2048,512,64
    w1=torch.randn(experts,2*intermediate,hidden,device='cuda',dtype=torch.bfloat16)*0.02
    w2=torch.randn(experts,hidden,intermediate,device='cuda',dtype=w1.dtype)*0.02
    result=[]
    for live,capacity in ((800,3200),(1000,4000),(1600,6400)):
        x=torch.randn(capacity,hidden,device='cuda',dtype=w1.dtype)*0.1
        ids=torch.full((capacity,1),-1,device='cuda',dtype=torch.int32)
        ids[:live,0]=torch.randint(0,experts,(live,),device='cuda')
        p=torch.zeros(capacity,1,device='cuda');p[:live].uniform_()
        routing=RoutingResult(ids,p,None)
        compact=RoutingResult(ids[:live],p[:live],None)
        padded=partial(expert_mlp,x,routing,w1,w2,padded=True,weight_after_fc2=True)
        dense=partial(expert_mlp,x[:live],compact,w1,w2,padded=True,weight_after_fc2=True)
        a,b=padded(),dense()
        assert torch.equal(a.rows[:live].view(torch.uint8),b.rows.view(torch.uint8))
        row={'live':live,'capacity':capacity,'padded_us':timing(padded),'compact_us':timing(dense),'bitwise':'passed'}
        padded_deferred=partial(padded,defer_weight_after_fc2=True)
        compact_deferred=partial(dense,defer_weight_after_fc2=True)
        before,after=padded_deferred(),compact_deferred()
        assert torch.equal(before.rows[:live].view(torch.uint8),after.rows.view(torch.uint8))
        row['padded_deferred_us']=timing(padded_deferred)
        row['compact_deferred_us']=timing(compact_deferred)
        tile_rows=16 if live<=experts*16 else 64 if live<=experts*64 else 128
        hinted=partial(padded_deferred,tile_rows=tile_rows)
        hint=hinted()
        assert torch.equal(before.rows[:live].view(torch.uint8),hint.rows[:live].view(torch.uint8))
        row['tile_rows']=tile_rows
        row['padded_with_tile_rows_us']=timing(hinted)
        result.append(row);print(json.dumps(row),flush=True)
    print('RESULT_JSON='+json.dumps(result),flush=True)


if __name__=='__main__':main()
