"""Pending GPU qualification of the opt-in schedule, including scattered slots and shared mapping."""

import json

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import SM90

pytestmark=SM90
FLAG="ISOEXEC_GDN_CPR_LATE_STATE_LOAD"


def _case(n,hk,hv,seed=741,*,padding=True):
    generator=torch.Generator().manual_seed(seed)
    count=n-1 if padding and n>1 else n
    rows=4*n+5
    order=torch.randperm(rows-1,generator=generator)+1
    active,moved=order[:count].cuda(),order[count:2*count].cuda()
    raw_slots=torch.full((n,),-1,device="cuda",dtype=torch.int32)
    raw_slots[:count]=active.int()
    mapping=(torch.arange(rows,device="cuda",dtype=torch.int32) % count)+1
    mapping[0]=0
    mapping[active]=torch.randperm(count,generator=generator).cuda().int()+1
    # Inactive radix snapshots may map to the same request workspace. Active
    # slots always own distinct positive request rows, as the existing API requires.
    q=torch.randn(n,hk,128,device="cuda",dtype=torch.bfloat16)*.1
    k=torch.randn_like(q)*.1
    v=torch.randn(n,hv,128,device="cuda",dtype=torch.bfloat16)*.1
    ab=torch.randn(n,2*hv,device="cuda",dtype=torch.bfloat16)*.1
    args=(q,k,v,ab[:,:hv],ab[:,hv:],torch.zeros(hv,device="cuda"),torch.zeros(hv,device="cuda"))
    return args,raw_slots,mapping,active,moved,rows,count


def _state(rows,hv,count,mapping):
    state=G.CprState.allocate_by_request(rows,hv,count+1,mapping,"cuda")
    state.work.fill_(255)  # Absent open rows must remain unobserved, even when poisoned.
    return state


@pytest.mark.parametrize("n,hk,hv,split",[(1,4,12,4),(3,2,4,1),(3,2,4,2),(3,2,4,4),
                                       (3,2,4,8),(176,4,12,1),(400,4,8,1),
                                       (219,4,12,1),(493,4,8,1)])
def test_late_matches_early_graphs_with_scrambled_slots_and_workspace_reassignment(n,hk,hv,split,monkeypatch):
    torch.manual_seed(740)
    args,slots,mapping,active,moved,rows,count=_case(n,hk,hv,padding=n not in (219,493))
    early,late=(_state(rows,hv,count,mapping) for _ in range(2))
    assert early.work_indices is late.work_indices
    graphs,outputs=[],[]
    for enabled,state in ((False,early),(True,late)):
        monkeypatch.setenv(FLAG,str(int(enabled)))
        for _ in range(2):G.decode(*args,state,slots,split=split)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=G.decode(*args,state,slots,split=split)
        graphs.append(graph);outputs.append(out)
        state.data.zero_();state.work.fill_(255)
    for step in range(68):
        if step==64:
            for state in (early,late):
                state.data.index_copy_(0,moved,state.data.index_select(0,active))
            # Boundary snapshots need no open-chunk copy. Reassign work rows on
            # the shared mapping before both graphs replay with their new slots.
            mapping[moved]=torch.arange(count,0,-1,device="cuda",dtype=torch.int32)
            slots[:count].copy_(moved.int())
        for tensor in args[:5]:tensor.normal_(std=.1)
        graphs[0].replay();graphs[1].replay()
        assert bitwise_equal(outputs[0][:count],outputs[1][:count]),(n,split,step)
    assert bitwise_equal(early.data,late.data)
    assert bitwise_equal(early.work,late.work)
    assert not bool(early.data[0].any()) and not bool(late.data[0].any())
    print(json.dumps({"N":n,"hv":hv,"split":split,"slot_layout":"scrambled",
                      "shared_mapping":True,"graph_replays":68,"bitwise":"passed"}),flush=True)


def test_same_work_arena_can_be_restored_and_used_by_both_schedules(monkeypatch):
    args,slots,mapping,active,_,rows,count=_case(3,2,4,seed=742)
    layout=G.record_layout()
    data_bytes=rows*4*layout["slot_bytes"]
    work_bytes=(count+1)*4*layout["work_bytes"]
    arena=torch.zeros(data_bytes+work_bytes,device="cuda",dtype=torch.uint8)
    state=G.CprState(arena[:data_bytes].view(rows,4,layout["slot_bytes"]),
                     arena[data_bytes:].view(count+1,4,layout["work_bytes"]),mapping)
    state.work.fill_(255)
    words=torch.tensor([0,-(2**31),1,0x7f800000,-0x800000,0x7fc01234,-1,0x800000],
                       device="cuda",dtype=torch.int32)
    initial=words.repeat(count*4*128*128//words.numel()).view(torch.float32).view(count,4,128,128)
    state.load_initial(active,initial)
    for step in range(66):
        data_before,work_before=state.data.clone(),state.work.clone()
        for tensor in args[:5]:tensor.normal_(std=.1)
        monkeypatch.setenv(FLAG,"0")
        expected=G.decode(*args,state,slots,split=1)
        data_after,work_after=state.data.clone(),state.work.clone()
        state.data.copy_(data_before);state.work.copy_(work_before)
        monkeypatch.setenv(FLAG,"1")
        actual=G.decode(*args,state,slots,split=1)
        assert bitwise_equal(actual[:count],expected[:count]),step
        assert bitwise_equal(state.data,data_after)
        assert bitwise_equal(state.work,work_after)


@pytest.mark.parametrize("alias",["work","slot_indices","output","device"])
def test_raw_late_entry_rejects_unsafe_aliases_before_launch(alias):
    args,slots,mapping,_,_,rows,count=_case(3,2,4,seed=743)
    state=_state(rows,4,count,mapping)
    data,work=state.data,state.work
    out=torch.empty(3,4,128,device="cuda",dtype=torch.bfloat16)
    if alias=="work":
        arena=torch.empty(max(data.numel(),work.numel()),device="cuda",dtype=torch.uint8)
        data,work=arena[:data.numel()].view_as(data),arena[:work.numel()].view_as(work)
    elif alias=="slot_indices":slots=work.flatten().view(torch.int32)[:3]
    elif alias=="output":out=data.flatten()[:out.numel()*2].view(torch.bfloat16).view_as(out)
    else:out=torch.empty(3,4,128,dtype=torch.bfloat16)
    reason="share a CUDA device" if alias=="device" else "storage overlap"
    with pytest.raises(RuntimeError,match=reason):
        G.extension().decode_late(*args,data,slots,slots,out,G.SCALE,1,work,mapping)
