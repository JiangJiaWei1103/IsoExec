"""The opt-in core schedule only admits independently owned writable buffers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from isoexec.core.flags import DEPLOYMENT, FLAGS, NUMERICS_SWITCHES
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G

SLOT_BYTES, WORK_BYTES, RECORD_BYTES = 67840, 70144, 168704


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(G, "record_layout", lambda: {
        "slot_bytes": SLOT_BYTES, "work_bytes": WORK_BYTES, "bytes": RECORD_BYTES})
    n, hk, hv, rows, requests = 3, 2, 4, 17, 5
    width = (2*hk+2*hv)*128+2*hv
    projection = torch.zeros(n,width,dtype=torch.bfloat16)
    q = projection[:,:hk*128].unflatten(1,(hk,128))
    k = projection[:,hk*128:2*hk*128].unflatten(1,(hk,128))
    v = projection[:,2*hk*128:(2*hk+hv)*128].unflatten(1,(hv,128))
    a,b = projection[:,-hv:],projection[:,-2*hv:-hv]
    A,dt = torch.zeros(hv),torch.zeros(hv)
    mapping = torch.arange(rows,dtype=torch.int32) % (requests-1)+1
    slots = torch.tensor([7,2,11],dtype=torch.int32)
    mapping[slots.long()] = torch.tensor([3,1,2],dtype=torch.int32)
    state = G.CprState(torch.zeros(rows,hv,SLOT_BYTES,dtype=torch.uint8),
                       torch.zeros(requests,hv,WORK_BYTES,dtype=torch.uint8),mapping)
    return SimpleNamespace(state=state,slots=slots,inputs=(q,k,v,a,b,A,dt),
                           out=torch.empty(n,hv,128,dtype=torch.bfloat16))


def eligible(case, *, fresh_output=True, slot_in=None, slot_out=None, out=None, inputs=None):
    return G._late_state_load_eligible(case.state, case.slots if slot_in is None else slot_in,
        case.slots if slot_out is None else slot_out, case.inputs if inputs is None else inputs,
        case.out if out is None else out, fresh_output=fresh_output)


def test_default_off_flag_is_declared_and_forwarded_to_engines():
    flag=next(flag for flag in FLAGS if flag.name=="ISOEXEC_GDN_CPR_LATE_STATE_LOAD")
    assert flag.default=="0" and flag.disposition==DEPLOYMENT and flag.read_sides=={"engine"}
    assert flag.name in NUMERICS_SWITCHES


def test_packed_readonly_views_and_equal_slot_arrays_are_eligible(case):
    assert eligible(case)
    assert case.inputs[0].untyped_storage().data_ptr()==case.inputs[1].untyped_storage().data_ptr()


def test_disjoint_views_of_a_shared_arena_remain_eligible(case):
    data,work=case.state.data,case.state.work
    arena=torch.empty(data.numel()+work.numel(),dtype=torch.uint8)
    case.state=replace(case.state,data=arena[:data.numel()].view_as(data),
                       work=arena[data.numel():].view_as(work))
    G._check_state(case.state,data.size(1),torch.device("cpu"))
    assert eligible(case)


def test_overlapping_request_work_is_refused_despite_legacy_shape_checks(case):
    data,work=case.state.data,case.state.work
    arena=torch.empty(max(data.numel(),work.numel()),dtype=torch.uint8)
    case.state=replace(case.state,data=arena[:data.numel()].view_as(data),
                       work=arena[:work.numel()].view_as(work))
    G._check_state(case.state,data.size(1),torch.device("cpu"))
    assert not eligible(case)


@pytest.mark.parametrize("which", ["work_indices","slot_in","slot_out","input","out"])
def test_aliases_into_writable_state_keep_the_early_schedule(case,which):
    data=case.state.data.flatten()
    if which=="work_indices":
        case.state=replace(case.state,work_indices=data[:case.state.rows*4].view(torch.int32))
        assert not eligible(case)
    elif which in ("slot_in","slot_out"):
        aliased=data[:case.slots.numel()*4].view(torch.int32)
        assert not eligible(case,**{which:aliased})
    elif which=="input":
        q=case.inputs[0]
        aliased=data[:q.numel()*2].view(torch.bfloat16).view_as(q)
        assert not eligible(case,inputs=(aliased,*case.inputs[1:]))
    else:
        aliased=data[:case.out.numel()*2].view(torch.bfloat16).view_as(case.out)
        assert not eligible(case,out=aliased)


def test_explicit_output_full_records_and_unknown_spans_are_ineligible(case):
    assert not eligible(case,fresh_output=False)
    request_work=case.state.work
    case.state=replace(case.state,work=None)
    assert not eligible(case)
    case.state=replace(case.state,work=request_work)
    assert G._tensor_byte_span(torch.empty(2,device="meta")) is None
    assert G._tensor_byte_span(torch.empty(0)) is None
    assert not eligible(case,out=torch.empty_like(case.out,device="meta"))


def test_readonly_strided_span_covers_its_gaps():
    data=torch.empty(32,dtype=torch.uint8)
    view=data[2:26:8]
    begin,end=G._tensor_byte_span(view)
    assert begin==data.data_ptr()+2 and end==data.data_ptr()+19


@pytest.mark.parametrize("mode", ["default","on","explicit_out","overlap","indices_alias","full_records"])
def test_decode_selects_only_the_qualified_opt_in_entry(case,monkeypatch,mode):
    calls=[]
    library=SimpleNamespace(decode=lambda *args:calls.append(("early",args)),
                            decode_late=lambda *args:calls.append(("late",args)))
    monkeypatch.setattr(G,"extension",lambda:library)
    monkeypatch.setattr(G,"_check_inputs",lambda *args:None)
    monkeypatch.delenv("ISOEXEC_GDN_CPR_LATE_STATE_LOAD",raising=False)
    if mode!="default":monkeypatch.setenv("ISOEXEC_GDN_CPR_LATE_STATE_LOAD","1")
    if mode=="overlap":
        data,work=case.state.data,case.state.work
        arena=torch.empty(max(data.numel(),work.numel()),dtype=torch.uint8)
        case.state=replace(case.state,data=arena[:data.numel()].view_as(data),
                           work=arena[:work.numel()].view_as(work))
    elif mode=="indices_alias":
        case.state=replace(case.state,work_indices=case.state.data.flatten()[:case.state.rows*4].view(torch.int32))
    elif mode=="full_records":
        case.state=G.CprState(torch.zeros(case.state.rows,case.out.size(1),RECORD_BYTES,dtype=torch.uint8))
    kwargs={"out":case.out} if mode=="explicit_out" else {}
    G.decode(*case.inputs,case.state,case.slots,split=1,**kwargs)
    assert len(calls)==1
    assert calls[0][0]==("late" if mode=="on" else "early")


@pytest.mark.parametrize("split",[2,4,8])
def test_higher_stack_split_variants_retain_early_loads(case,monkeypatch,split):
    calls=[]
    library=SimpleNamespace(decode=lambda *args:calls.append("early"),
                            decode_late=lambda *args:calls.append("late"))
    monkeypatch.setattr(G,"extension",lambda:library)
    monkeypatch.setattr(G,"_check_inputs",lambda *args:None)
    monkeypatch.setenv("ISOEXEC_GDN_CPR_LATE_STATE_LOAD","1")
    G.decode(*case.inputs,case.state,case.slots,split=split)
    assert calls==["early"]
