"""Row-strided conv update preserves the old contiguous path, padding words and graph replay."""

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.conv_sm90 import ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("n,d", [(1, 2560), (17, 2048), (176, 2560), (400, 2048)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_update_rows_match_contiguous_for_padding_layouts_and_owned_outputs(n,d,dtype):
    torch.manual_seed(913)
    owner = torch.randn(n, d+128, device="cuda", dtype=dtype)
    x = owner[:, :d]
    idx = torch.arange(1, n+1, device="cuda", dtype=torch.int32)
    if n > 1:
        idx[0], idx[-1] = 0, -1
        words = ([0,-32768,0x7f80,-128,0x7fc1,1,-1,0x80] if dtype==torch.bfloat16
                 else [0,-(2**31),0x7f800000,-0x800000,0x7fc01234,1,-1,0x800000])
        ints = torch.tensor(words,device="cuda",dtype=torch.int16 if dtype==torch.bfloat16 else torch.int32)
        x[0,:8].copy_(ints.view(dtype))
        x[-1,:8].copy_(ints.flip(0).view(dtype))
    w = torch.randn(d,4,device="cuda",dtype=dtype)*.2
    b = torch.randn(d,device="cuda",dtype=dtype)*.1
    for layout in (0,1,2):
        initial = torch.randn(n+1,d,3,device="cuda",dtype=dtype)
        def state(layout=layout,initial=initial):
            if layout==0:return initial.clone()
            if layout==1:return initial.transpose(1,2).contiguous().transpose(1,2)
            result=torch.empty(n+1,d,6,device="cuda",dtype=dtype)[:,:,::2]
            return result.copy_(initial)
        for bias in (None,b):
            for activation in (None,"silu"):
                ref_state = state()
                expected = ops.update(x.contiguous(),ref_state,w,bias,cache_indices=idx,activation=activation)
                for destination in (None,torch.empty(n,d+64,device="cuda",dtype=dtype)[:,:d]):
                    current = state()
                    before=owner.clone()
                    result=ops.update(x,current,w,bias,cache_indices=idx,activation=activation,out=destination)
                    assert bitwise_equal(result,expected)
                    assert bitwise_equal(current,ref_state)
                    assert bitwise_equal(owner,before),"an owned output must not mutate q/k/v or adjacent columns"
                inplace = owner.clone()
                current = state()
                result=ops.update(inplace[:,:d],current,w,bias,cache_indices=idx,
                                  activation=activation,out=inplace[:,:d])
                assert bitwise_equal(result,expected) and bitwise_equal(current,ref_state)
                assert bitwise_equal(inplace[:,d:],owner[:,d:])


def test_row_strides_and_padding_update_on_each_graph_replay():
    torch.manual_seed(914)
    n,d=176,2560
    owner=torch.randn(n,d+512,device="cuda",dtype=torch.bfloat16)
    x=owner[:,:d]
    idx=torch.arange(1,n+1,device="cuda",dtype=torch.int32)
    state=torch.randn(n+1,d,3,device="cuda",dtype=torch.bfloat16)
    initial=state.clone()
    reference=state.clone()
    w=torch.randn(d,4,device="cuda",dtype=torch.bfloat16)*.2
    for _ in range(2):ops.update(x,state,w,cache_indices=idx)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=ops.update(x,state,w,cache_indices=idx)
    state.copy_(initial)
    for _ in range(4):
        owner.normal_()
        idx[0],idx[-1]=0,-1
        before=owner.clone()
        expected=ops.update(x.contiguous(),reference,w,cache_indices=idx)
        graph.replay()
        assert bitwise_equal(out,expected)
        assert bitwise_equal(state,reference)
        assert bitwise_equal(owner,before)
