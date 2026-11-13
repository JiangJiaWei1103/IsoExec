"""P2P expert return moves every FP32 word unchanged and preserves the existing combine."""

import datetime
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _same(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def _combine(routed,shared):
    from isoexec.ops.moe.moe_sm90.moe_combine_kernel import fused_fixed_order_combine
    assert shared is None
    return fused_fixed_order_combine(routed.rows,routed.extra,
               (routed.routing.indices.shape[0],routed.rows.shape[1]),rows=routed.combine_rows)


def _time(graph):
    for _ in range(4):graph.replay()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):graph.replay()
    end.record();end.synchronize()
    result=torch.tensor(start.elapsed_time(end)*1000/32,device='cuda')
    dist.all_reduce(result,op=dist.ReduceOp.MAX)
    return result.item()


def _pattern(routes,owners,hidden):
    col=torch.arange(hidden,device='cuda',dtype=torch.int32)
    values=routes.int()[:,None]*104729+col[None,:]*13007+owners.int()[:,None]*524287
    special=torch.tensor([0,-(2**31),1,-(2**31)+1,0x7f800000,-0x800000,0x7fc01234,-1],
                          device='cuda',dtype=torch.int32)
    values[:,:8]=special
    return values


def _worker(rank,world,port):
    os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),ISOEXEC_MOE_EP_P2P='1')
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',rank=rank,world_size=world,
                            timeout=datetime.timedelta(seconds=120))
    from isoexec.ops.moe import engine_p2p as P
    from isoexec.ops.moe import expert_parallel as E
    from isoexec.ops.moe.carriers import RoutingResult
    from isoexec.ops.moe.moe_sm90.integration import expert_mlp
    from isoexec.schema import Axis, Placement
    group=dist.group.WORLD
    device=torch.device('cuda',rank)
    with torch.no_grad():
        for t,h,k,experts in ((7,137,3,32),(400,2048,8,256)):
            local=experts//world
            pool=P.pool_for(group,device,world,h,k)
            assert pool is not None,'P2P eligibility must engage'
            for skew in (False,True):
                g=torch.Generator(device=device).manual_seed(221)
                x=torch.randn(t,h,device=device,dtype=torch.bfloat16,generator=g)
                ids=(torch.arange(k,device=device).expand(t,-1).int().contiguous() if skew else
                     torch.rand(t,experts,device=device,generator=g).topk(k,1).indices.int())
                probs=torch.rand(t,k,device=device,generator=g)
                capacity=(t+world-1)//world*k
                _,_,positions,ascending,_,inverse=P.inputs(x,ids,probs,world=world,rank=rank,
                                      local_experts=local,capacity=capacity,padding_expert=-1)
                routes=torch.arange(t*k,device=device,dtype=torch.int64)
                owners=ids.flatten()//local
                owned=owners==rank
                original=torch.full((world*capacity,h),0x7fc00001,device=device,dtype=torch.int32)
                original.index_copy_(0,positions[owned].long(),_pattern(routes[owned],owners[owned],h))
                permutation=torch.randperm(world*capacity,device=device)
                result,tokens,rows=P.return_terms(original[permutation].view(torch.float32),permutation,
                     positions,ascending,ids,pool=pool,world=world,local_experts=local,row_routes=inverse)
                expected=torch.empty_like(original[:t*k])
                dest=(routes//k)*k+ids.argsort(1).argsort(1).flatten()
                expected.index_copy_(0,dest,_pattern(routes,owners,h))
                _same(result.view(torch.int32),expected)
                assert torch.equal(tokens,torch.arange(t,device=device).repeat_interleave(k))
                assert torch.equal(rows,torch.arange(t*k,device=device,dtype=torch.int32).view(t,k))
                from isoexec.ops.moe.carriers import ExpertOutputs
                folded=P.return_folded(original[permutation].view(torch.float32),permutation,
                     positions,ascending,ids,pool=pool,world=world,local_experts=local,row_routes=inverse)
                _same(folded,_combine(ExpertOutputs(result,'permuted',RoutingResult(ids,probs,None),
                                                   extra=tokens,combine_rows=rows),None))
                probability_words=torch.randint(-(2**31),2**31-1,(t,k),device=device,dtype=torch.int32,
                                                 generator=torch.Generator(device=device).manual_seed(127))
                probabilities=probability_words.view(torch.float32)
                _,metadata,positions,ascending,_,inverse=P.inputs(x,ids,probabilities,world=world,rank=rank,
                                      local_experts=local,capacity=capacity,padding_expert=-1)
                weighted_pool=P.pool_for(group,device,world,h,k,wire_bf16=True)
                assert weighted_pool is not None and weighted_pool.out.element_size()==2
                result,tokens,rows=P.return_terms(original[permutation].view(torch.float32),permutation,
                     positions,ascending,ids,pool=weighted_pool,world=world,local_experts=local,
                     row_routes=inverse,probabilities=metadata[:,1].view(torch.float32))
                wanted=(_pattern(routes,owners,h).view(torch.float32).bfloat16()*probabilities.flatten()[:,None].bfloat16()).float()
                expected=torch.empty_like(wanted).index_copy_(0,dest,wanted)
                _same(result,expected)
                folded=P.return_folded(original[permutation].view(torch.float32),permutation,
                     positions,ascending,ids,pool=weighted_pool,world=world,local_experts=local,
                     row_routes=inverse,probabilities=metadata[:,1].view(torch.float32))
                _same(folded,_combine(ExpertOutputs(result,'permuted',RoutingResult(ids,probabilities,None),
                                                   extra=tokens,combine_rows=rows),None))
        # The production expert dimensions, identical weights/inputs for old/new dispatch.
        t,h,k,experts,intermediate=int(os.environ.get('ISOEXEC_TEST_EP_TOKENS','400')),2048,8,256,512
        torch.manual_seed(781)
        x=torch.randn(t,h,device='cuda',dtype=torch.bfloat16)*0.1
        ids=torch.rand(t,experts,device='cuda').topk(k,1).indices.int()
        probs=torch.rand(t,k,device='cuda')
        routing=RoutingResult(ids,probs,None)
        g=torch.Generator(device=device).manual_seed(900+rank)
        w1=torch.randn(experts//world,2*intermediate,h,device=device,dtype=x.dtype,generator=g)*0.02
        w2=torch.randn(experts//world,h,intermediate,device=device,dtype=x.dtype,generator=g)*0.02
        placement=Placement(tp=Axis(world,rank,group),ep=Axis(world,rank,group),dp=Axis(1,0,None),
                    pp=Axis(1,0,None),etp=Axis(1,0,None),cp=Axis(1,0,None),side='engine',leaves=8)
        from isoexec.ops.moe.eager import combine_fixed_order
        from isoexec.ops.moe.moe_sm90.integration import engine_combine
        folded_combine=engine_combine(combine_fixed_order)
        assert folded_combine.supports_peer_fold_fp32
        assert not engine_combine(_combine).supports_peer_fold_fp32
        functions=[E.engine_expert_dispatch(expert_mlp,ep=world,ep_rank=rank,ep_group=group,
                       combine=cb,placement=placement,p2p_return=mode)
                   for mode,cb in ((False,_combine),(True,_combine),(True,folded_combine))]
        graphs,outputs=[],[]
        for fn in functions:
            for _ in range(3):fn(x,routing,w1,w2,weight_after_fc2=True)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):out=fn(x,routing,w1,w2,weight_after_fc2=True).rows
            graphs.append(graph);outputs.append(out)
        # Keep the first two balanced across owners for a large prefill: routing
        # every token to one expert would measure a deliberately skewed workload.
        for expert in ((-1,) if t>1024 else (0,experts-k,-1)):
            if expert<0:ids.copy_(torch.rand(t,experts,device=device).topk(k,1).indices.int())
            else:ids.copy_((torch.arange(k,device=device)+expert).expand(t,-1))
            probs.uniform_()
            # Repeated one-call graphs exercise the overwrite barrier on odd call counts.
            for _ in range(3):
                for graph in graphs:graph.replay()
                for actual in outputs[1:]:_same(outputs[0],actual)
        assert E.engine_ep_census_state()['peer_returns']>0
        assert any(pool.out_dtype==torch.bfloat16 for pool in P._POOLS.values())
        timing={name:_time(graph) for name,graph in zip(('nccl_return','peer_return','peer_fold'),graphs)}
        if rank==0:
            print(json.dumps({'case':'MoE dispatch plus real experts','T':t,'H':h,'K':k,'E':experts,
                       'I':intermediate,'world':world,'median_us':timing,'bitwise':'passed'}),flush=True)
        del graph,graphs,outputs,out
        torch.cuda.synchronize()
    P._POOLS.clear();P._ADMIT.clear();P._DECLINED.clear()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count()<2,reason='multiple SM90 GPUs required')
def test_peer_return_words_real_experts_graph_and_timing():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    world=int(os.environ.get('ISOEXEC_TEST_EP_WORLD','2'))
    mp.spawn(_worker,args=(world,port),nprocs=world,join=True)


# The post-FC2 cast/mul is a new implementation of the existing Torch sequence.
# Check every possible BF16 pair after FP32-to-BF16 narrowing, not just finite random values.
import triton
import triton.language as tl

from isoexec.ops.moe.engine_p2p import _weight_after_fc2


@triton.jit
def _weight_pairs(A,B,C,WIRE,N:tl.constexpr,BLOCK:tl.constexpr):
    off=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    a=tl.load(A+off,off<N,other=0)
    b=tl.load(B+off,off<N,other=0)
    result=_weight_after_fc2(a,b)
    tl.store(C+off,result,off<N)
    tl.store(WIRE+off,result,off<N)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_every_bf16_pair_matches_torch_post_fc2_weighting():
    chunk=1<<24
    index=torch.arange(chunk,device='cuda',dtype=torch.int32)
    probability=(index&0xffff).to(torch.int16).view(torch.bfloat16).float()
    output=torch.empty(chunk,device='cuda')
    wire=torch.empty(chunk,device='cuda',dtype=torch.bfloat16)
    for high in range(256):
        root=((index>>16)+high*256).to(torch.int16).view(torch.bfloat16).float()
        expected=(root.bfloat16()*probability.bfloat16()).float()
        _weight_pairs[(triton.cdiv(chunk,1024),)](root,probability,output,wire,chunk,1024,
                                                  num_warps=4,enable_fp_fusion=False)
        assert torch.equal(output.view(torch.int32),expected.view(torch.int32)),high
        assert torch.equal(wire.float().view(torch.int32),expected.view(torch.int32)),('wire',high)
    print(json.dumps({'post_fc2_bf16_pairs_checked':2**32,'bitwise':'passed'}),flush=True)
