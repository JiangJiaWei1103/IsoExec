"""Direct packed-prefix decode retains input words, full state and graph replay across slot moves."""

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import SM90, state_equal

pytestmark = SM90


@pytest.mark.parametrize("by_request", [False, True])
def test_decode_packed_prefix_matches_cat_across_boundaries_and_graph_replay(by_request,monkeypatch):
    from isoexec.ops.gdn.conv_sm90 import integration as conv
    from isoexec.ops.gdn.gdn_cpr_sm90.engine_state import CprSm90GDN

    monkeypatch.setenv("ISOEXEC_GDN_KERNEL","cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS","1")
    monkeypatch.delenv("ISOEXEC_GDN_NATIVE_STATE",raising=False)
    monkeypatch.delenv("ISOEXEC_GDN_CPR_APC",raising=False)
    monkeypatch.setenv("ISOEXEC_GDN_CPR_SLEEP","0")
    torch.manual_seed(113)
    n,hk,hv,d=3,2,4,128
    kd,vd=hk*d,hv*d
    width=2*kd+2*vd+2*hv
    projection=torch.randn(n,width,device="cuda",dtype=torch.bfloat16)*.1
    q=projection[:,:kd].unflatten(1,(hk,d))
    k=projection[:,kd:2*kd].unflatten(1,(hk,d))
    v=projection[:,2*kd:2*kd+vd].unflatten(1,(hv,d))
    b=projection[:,2*kd+2*vd:2*kd+2*vd+hv]
    a=projection[:,-hv:]
    slots=torch.tensor([1,2,0],device="cuda",dtype=torch.int32)
    weight=torch.randn(2*kd+vd,4,device="cuda",dtype=torch.bfloat16)*.2
    A,dt=torch.zeros(hv,device="cuda"),torch.zeros(hv,device="cuda")

    def pool():
        request={"request_rows":3,"work_indices":torch.tensor([0,1,2,0,0],device="cuda",dtype=torch.int32)} if by_request else {}
        return CprSm90GDN(capacity=4,chunk_size=64,conv_weight=weight,conv_bias=None,
            A_log=A,dt_bias=dt,num_k_heads=hk,head_k_dim=d,num_v_heads=hv,head_v_dim=d,
            activation="silu",dtype=torch.bfloat16,device="cuda",**request)

    active=bool(conv._INSTALLED)
    conv.install()
    try:
        direct,reference=pool(),pool()
        for _ in range(2):direct.decode_qkv_rows(slots,q,k,v,a,b)
        graph=torch.cuda.CUDAGraph()
        with monkeypatch.context() as check:
            def no_cat(*args,**kwargs):raise AssertionError("packed q/k/v decode launched a cat")
            check.setattr(torch,"cat",no_cat)
            with torch.cuda.graph(graph):
                normalized=torch.where(slots>0,slots,-1)
                out=direct.decode_qkv_rows(slots,q,k,v,a,b,slot_in=normalized)
        direct.records.data.zero_()
        direct.conv_state.zero_()
        if direct.records.work is not None:direct.records.work.zero_()
        active_rows=[1,2]
        for step in range(68):
            if step==64:
                for owner in (direct,reference):
                    owner.records.data[3:5].copy_(owner.records.data[1:3])
                    owner.conv_state[3:5].copy_(owner.conv_state[1:3])
                    if by_request:owner.records.work_indices[3:5].copy_(
                        torch.tensor([2,1],device="cuda",dtype=torch.int32))
                slots.copy_(torch.tensor([3,4,0],device="cuda",dtype=torch.int32))
                active_rows=[3,4]
            projection.normal_(std=.1)
            before=projection.clone()
            mixed=torch.cat([t.flatten(1) for t in (q,k,v)],dim=1)
            want=reference.decode_rows(slots,mixed,a,b)
            graph.replay()
            assert bitwise_equal(out[:2],want[:2])
            assert bitwise_equal(projection,before),"raw q/k/v, z and gates were overwritten"
        assert state_equal(direct.records,reference.records,active_rows)
        assert bitwise_equal(direct.conv_state,reference.conv_state)
        assert not bool(direct.records.data[0].any()) and not bool(direct.conv_state[0].any())
    finally:
        if not active:conv.uninstall()
