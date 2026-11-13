"""Keep FP32 subtree inputs and move only their existing final BF16 round."""

import datetime
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def same(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def timing(fn):
    for _ in range(2):fn()
    graph=torch.cuda.CUDAGraph()
    # Two calls retain the existing double-buffer input phase across replays.
    with torch.cuda.graph(graph):
        fn();out=fn()
    samples=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(16):graph.replay()
        b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/32)
    result=torch.tensor(sorted(samples)[1],device='cuda')
    dist.all_reduce(result,op=dist.ReduceOp.MAX)
    del graph,out
    return result.item()


def worker(rank,world,port):
    os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',rank=rank,world_size=world,timeout=datetime.timedelta(seconds=100))
    from isoexec.ops.collectives.pik import allreduce as ar
    ar.set_root_cast_enabled(True)
    group=dist.group.WORLD
    results=[]
    with torch.no_grad():
        for rows,width in ((1,5120),(176,5120),(512,5120),(8192,5120),(32768,5120)):
            torch.manual_seed(771+rank)
            # These two BF16 leaves have an FP32 subtree which must stay FP32 on input.
            x=torch.randn(rows,width,device='cuda',dtype=torch.bfloat16).float()
            x+=torch.randn(rows,width,device='cuda',dtype=torch.bfloat16).float()/256
            specials=torch.tensor([0,-2**31,1,-2**31+1,0x7f800000,-0x800000,0x7fc01234,-1],
                                   device='cuda',dtype=torch.int32)
            x.view(torch.int32).view(-1)[:8]=specials
            ref=lambda x=x:ar.tree_all_reduce(x,group=group).bfloat16()
            new=lambda x=x:ar.tree_all_reduce_rounded(x,group=group)
            expected=ref().clone();got=new().clone();same(got,expected)
            for _ in range(3):same(new(),ref())
            if rows==176:
                held=new();held_reference=held.clone();original=x.clone()
                x.zero_();new();same(held,held_reference)
                x.copy_(original)
            before,after=timing(ref),timing(new)
            row={'M':rows,'N':width,'before_us':before,'after_us':after,'bitwise':'passed'}
            results.append(row)
            if rank==0:print(json.dumps(row),flush=True)
        # Unseen aligned lengths reuse admission; they may not synchronize to re-admit.
        before=ar.root_cast_counts()['admitted']
        for rows in (513,619,777,1025):
            x=torch.randn(rows,5120,device='cuda')
            same(ar.tree_all_reduce_rounded(x,group=group),ar.tree_all_reduce(x,group=group).bfloat16())
        assert ar.root_cast_counts()['admitted']==before
        assert ar.root_cast_counts()['absorbed']>0
        if rank==0:print(json.dumps({'world':world,'new_size_admissions':0,
                                    'root_cast':ar.root_cast_counts(),'results':results}),flush=True)
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count()<2,reason='multiple SM90 GPUs required')
def test_root_cast_with_bf16_leaves_and_new_prefill_sizes():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    world=int(os.environ.get('ISOEXEC_TEST_EP_WORLD','2'))
    mp.spawn(worker,args=(world,port),nprocs=world,join=True)
