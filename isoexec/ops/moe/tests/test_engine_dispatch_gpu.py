"""Integer EP packing preserves all words, stable route positions and graph replay."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def reference(x, indices, probs, ep, local, capacity, padding):
    n, k = indices.shape
    flat = indices.long().flatten()
    owner = flat // local
    hot = torch.nn.functional.one_hot(owner, ep)
    within = (hot.cumsum(0) - 1).gather(1, owner[:, None]).flatten()
    slots = owner * capacity + within
    tokens = torch.arange(n, device=x.device).repeat_interleave(k)
    asc = indices.argsort(1).argsort(1).flatten().long()
    rows = x.new_zeros(ep * capacity, x.shape[1])
    rows.index_copy_(0, slots, x.index_select(0, tokens))
    exp = torch.full((ep * capacity,), padding, device=x.device, dtype=torch.int32)
    exp.index_copy_(0, slots, (flat % local).int())
    prob = probs.new_zeros(ep * capacity)
    prob.index_copy_(0, slots, probs.flatten())
    return slots, tokens, asc, rows, torch.stack((exp, prob.view(torch.int32)), 1), hot.sum(0)


def check(got, want):
    for a, b in zip(got, want):
        if a.is_floating_point():
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        else:
            assert torch.equal(a, b)


@pytest.mark.parametrize("n,k,h,ep", [(1, 2, 128, 2), (100, 8, 2048, 4), (101, 8, 2048, 4),
                                       (7, 3, 137, 4), (1024, 8, 128, 4), (2048, 8, 32, 4)])
@pytest.mark.parametrize("padding", [-1, 0])
def test_pack_words_positions_and_graph_replay(n, k, h, ep, padding):
    from isoexec.ops.moe.engine_dispatch import pack_routes, restore_terms

    torch.manual_seed(836)
    local = 16
    x = torch.randint(-32768, 32767, (n, h), device="cuda", dtype=torch.int16).view(torch.bfloat16)
    # Include signed zeros, NaNs, infinities and subnormals in probability words.
    probs = torch.randint(-(2**31), 2**31 - 1, (n, k), device="cuda", dtype=torch.int32).view(torch.float32)
    special = torch.tensor([0, -(2**31), 0x7f800000, -0x800000, 0x7fc01234, 1, -1, 0x00800000],
                           device="cuda", dtype=torch.int32)
    probs.view(torch.int32).flatten()[:min(n * k, 8)] = special[:min(n * k, 8)]
    idx = torch.rand(n, ep * local, device="cuda").topk(k, dim=1).indices.int()
    capacity = (n + 3) * k
    back = torch.randint(-(2**31), 2**31 - 1, (ep * capacity, h), device="cuda", dtype=torch.int32).view(torch.float32)
    with torch.no_grad():
        for _ in range(3):
            pack_routes(x, idx, probs, ep=ep, local_experts=local, capacity=capacity, padding_expert=padding)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = pack_routes(x, idx, probs, ep=ep, local_experts=local, capacity=capacity, padding_expert=padding)
            restored = restore_terms(back, got[0], got[2], k)
        for one_owner in (False, True):
            if one_owner:
                idx.copy_(torch.rand(n, local, device="cuda").topk(k, dim=1).indices.int())
            graph.replay()
            check(got, reference(x, idx, probs, ep, local, capacity, padding))
            slots, tokens, ascending = got[:3]
            expected = back.new_empty(n * k, h).index_copy_(0, tokens * k + ascending, back.index_select(0, slots))
            assert torch.equal(restored.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("t,k,world", [(7, 2, 4), (400, 8, 4), (405, 8, 4), (8192, 8, 4)])
@pytest.mark.parametrize("strided", [False, True])
def test_reused_inputs_are_the_all_to_all_receive_words(t, k, world, strided):
    from isoexec.ops.moe.engine_dispatch import reuse_tp_inputs

    torch.manual_seed(994)
    h, local = 137, 64
    stride = 2 if strided else 1
    x = torch.randint(-32768, 32767, (t, h * stride), device="cuda", dtype=torch.int16)[:, ::stride]
    x = x.view(torch.bfloat16)
    ids = torch.rand(t, world * local, device="cuda").topk(k, dim=1).indices
    probs = torch.randint(-(2**31), 2**31 - 1, (t, k * stride), device="cuda", dtype=torch.int32)[:, ::stride]
    probs = probs.view(torch.float32)
    capacity = ((t + world - 1) // world + 3) * k
    with torch.no_grad():
        for skew in (False, True):
            if skew:
                ids.copy_(torch.arange(k, device="cuda").expand(t, -1))
            sent = [reference(x[t * r // world:t * (r + 1) // world],
                              ids[t * r // world:t * (r + 1) // world],
                              probs[t * r // world:t * (r + 1) // world], world, local, capacity, -1)
                    for r in range(world)]
            for rank in range(world):
                got = reuse_tp_inputs(x, ids, probs, world=world, rank=rank, local_experts=local,
                                      capacity=capacity, padding_expert=-1)
                rows = torch.cat([s[3][rank * capacity:(rank + 1) * capacity] for s in sent])
                metadata = torch.cat([s[4][rank * capacity:(rank + 1) * capacity] for s in sent])
                check(got, (rows, metadata, *sent[rank][:3], sent[rank][5]))


def test_new_token_counts_reuse_jit_kernels_and_live_scalars(monkeypatch):
    import json

    from triton.runtime.jit import JITFunction

    from isoexec.ops.collectives.pik_bootstrap import ensure_pik
    ensure_pik()
    from pik import fastlaunch as F

    from isoexec.ops.moe.engine_dispatch import pack_routes, restore_terms, reuse_tp_inputs

    world, local, h, k = 4, 16, 137, 8
    generator = torch.Generator(device='cuda').manual_seed(611)
    def inputs(t):
        x = torch.randint(-32768, 32767, (t,h), device='cuda',dtype=torch.int16,generator=generator).view(torch.bfloat16)
        ids = torch.rand(t,world*local,device='cuda',generator=generator).topk(k,dim=1).indices.int()
        p = torch.randint(-(2**31),2**31-1,(t,k),device='cuda',dtype=torch.int32,generator=generator).view(torch.float32)
        return x,ids,p

    def pack(t):
        x,ids,p=inputs(t)
        capacity=(t+3)*k
        got=pack_routes(x,ids,p,ep=world,local_experts=local,capacity=capacity,padding_expert=-1)
        check(got,reference(x,ids,p,world,local,capacity,-1))
        back=torch.randint(-(2**31),2**31-1,(world*capacity,h),device='cuda',dtype=torch.int32).view(torch.float32)
        out=restore_terms(back,got[0],got[2],k)
        want=back.new_empty(t*k,h).index_copy_(0,got[1]*k+got[2],back.index_select(0,got[0]))
        assert torch.equal(out.view(torch.uint8),want.view(torch.uint8))

    def reuse(t):
        x,ids,p=inputs(t)
        capacity=((t+world-1)//world+3)*k
        sent=[reference(x[t*r//world:t*(r+1)//world],ids[t*r//world:t*(r+1)//world],
                        p[t*r//world:t*(r+1)//world],world,local,capacity,-1) for r in range(world)]
        for rank in range(world):
            got=reuse_tp_inputs(x,ids,p,world=world,rank=rank,local_experts=local,capacity=capacity,padding_expert=-1)
            rows=torch.cat([s[3][rank*capacity:(rank+1)*capacity] for s in sent])
            meta=torch.cat([s[4][rank*capacity:(rank+1)*capacity] for s in sent])
            check(got,(rows,meta,*sent[rank][:3],sent[rank][5]))

    with torch.no_grad():
        monkeypatch.setattr(F,'_ENABLED',False)
        pack(66)
        reuse(264)
        def no_compile(*args,**kwargs):
            raise AssertionError('new token count caused JIT compilation within the warmed BLOCK')
        monkeypatch.setattr(JITFunction,'_do_compile',no_compile)
        for enabled in (False,True):
            monkeypatch.setattr(F,'_ENABLED',enabled)
            for n in (67,68,79,80,100,101,127,128):
                pack(n)
            for t in (265,266,279,280,399,400,403,405,511,512):
                reuse(t)
        print(json.dumps({'new_token_counts':18,'ep_world':world,'unexpected_compiles':0,
                          'memo_on_and_off':'passed','bitwise':'passed'}),flush=True)


@pytest.mark.parametrize('reuse',[False,True])
@pytest.mark.parametrize('capacity',[800,1048])
def test_small_prefix_clears_padding_without_an_extra_fill(monkeypatch,reuse,capacity):
    from isoexec.ops.moe.engine_dispatch import pack_routes, reuse_tp_inputs
    t,h,k,world,local=(400 if reuse else 100),137,8,4,16
    x=torch.randn(t,h,device='cuda',dtype=torch.bfloat16)
    ids=torch.rand(t,world*local,device='cuda').topk(k,dim=1).indices.int()
    probs=torch.rand(t,k,device='cuda')
    full=torch.full
    calls=[]
    def counted(*args,**kwargs):
        calls.append(args[0])
        return full(*args,**kwargs)
    monkeypatch.setattr(torch,'full',counted)
    with torch.no_grad():
        if reuse:
            got=reuse_tp_inputs(x,ids,probs,world=world,rank=0,local_experts=local,
                                capacity=capacity,padding_expert=-1)
        else:
            got=pack_routes(x,ids,probs,ep=world,local_experts=local,
                            capacity=capacity,padding_expert=-1)
        assert len(calls)==(0 if capacity==800 else 1)
        monkeypatch.setattr(torch,'full',full)
        if reuse:
            sent=[reference(x[t*r//world:t*(r+1)//world],ids[t*r//world:t*(r+1)//world],
                            probs[t*r//world:t*(r+1)//world],world,local,capacity,-1) for r in range(world)]
            rows=torch.cat([s[3][:capacity] for s in sent])
            meta=torch.cat([s[4][:capacity] for s in sent])
            check(got,(rows,meta,*sent[0][:3],sent[0][5]))
        else:
            check(got,reference(x,ids,probs,world,local,capacity,-1))


def test_first_eager_call_precompiles_every_bounded_prefix_block(monkeypatch):
    import json

    from triton.runtime.jit import JITFunction

    from isoexec.ops.collectives.pik_bootstrap import ensure_pik
    ensure_pik()
    from pik import fastlaunch as F

    from isoexec.ops.moe.engine_dispatch import pack_routes, reuse_tp_inputs
    world,local,k,h=4,43,8,17
    def args(t):
        x=torch.randn(t,h,device='cuda',dtype=torch.bfloat16)
        ids=torch.rand(t,world*local,device='cuda').topk(k,1).indices.int()
        probs=torch.rand(t,k,device='cuda')
        return x,ids,probs
    with torch.no_grad():
        monkeypatch.setattr(F,'_ENABLED',False)
        x,idx,p=args(1)
        pack_routes(x,idx,p,ep=world,local_experts=local,capacity=k,padding_expert=-1)
        x,idx,p=args(world)
        reuse_tp_inputs(x,idx,p,world=world,rank=0,local_experts=local,capacity=k,padding_expert=-1)
        def reject(*a,**kw):
            raise AssertionError('a new BLOCK compiled after the first eager model-geometry warmup')
        monkeypatch.setattr(JITFunction,'_do_compile',reject)
        for n in (2,5,9,17,33,65,129,257,513,1025,2048):
            x,idx,p=args(n)
            pack_routes(x,idx,p,ep=world,local_experts=local,capacity=n*k,padding_expert=-1)
            x,idx,p=args(n*world)
            for rank in range(world):
                reuse_tp_inputs(x,idx,p,world=world,rank=rank,local_experts=local,
                                capacity=n*k,padding_expert=-1)
        torch.cuda.synchronize()
        print(json.dumps({'prefix_block_warmup':'all 15 BLOCKs at first eager use',
                          'new_block_compiles_after_warmup':0}),flush=True)
