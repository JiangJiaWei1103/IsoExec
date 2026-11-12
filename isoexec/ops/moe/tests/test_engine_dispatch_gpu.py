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
