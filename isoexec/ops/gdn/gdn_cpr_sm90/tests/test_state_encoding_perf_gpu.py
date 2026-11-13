"""Exhaustive encoding words and decode parity/timing against the unchanged 4ed9ece3 kernel."""

import json
import os
from functools import lru_cache
from pathlib import Path

import pytest
import torch

from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import SM90, ids

pytestmark=SM90


@lru_cache(None)
def probe_extension():
    from torch.utils.cpp_extension import load

    from isoexec.ops.build_cache import DIAGNOSTIC_FLAGS, NUMERICS_FLAGS
    baseline=Path(os.environ['ISOEXEC_GDN_BASELINE_CSRC'])
    source=Path(__file__).parent/'csrc/state_encoding_probe.cu'
    build=Path('/root/.cache/isoexec_state_encoding_probe')
    build.mkdir(parents=True,exist_ok=True)
    return load(name='isoexec_state_encoding_probe',sources=[str(source),str(baseline/'decode.cu')],
                build_directory=str(build),extra_include_paths=[str(Path(G.__file__).parent/'csrc')],
                extra_cflags=['-O3','-std=c++20'],extra_ldflags=['-lcuda'],
                extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a',
                                  '--expt-relaxed-constexpr','-Dgdn_cpr_decode=isoexec_decode_before_reference',
                                  *NUMERICS_FLAGS,*DIAGNOSTIC_FLAGS])


def test_all_fp32_words_restore_exactly_and_match_native_bf16_rounding():
    errors=probe_extension().check_encoding().cpu().tolist()
    assert errors==[0,0,0],errors
    print(json.dumps({'fp32_words_checked':2**32,'raw_bits_errors':errors[0],
                      'bf16_operand_errors':errors[1],'paired_inverse_errors':errors[2]}),flush=True)


def _time(graph):
    for _ in range(8): graph.replay()
    torch.cuda.synchronize()
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(128): graph.replay()
    end.record();end.synchronize()
    return begin.elapsed_time(end)*1000/128


@pytest.mark.parametrize('n,hv',[(176,12),(400,8)])
def test_request_decode_matches_before_and_measure(n,hv):
    from isoexec.ops._testing import bitwise_equal
    torch.manual_seed(911)
    hk=4
    mapping=torch.arange(n+1,device='cuda',dtype=torch.int32)
    state=G.CprState.allocate_by_request(n+1,hv,n+1,mapping,'cuda')
    slots=ids(range(1,n+1))
    state.work.zero_()
    initial=torch.randn(n,hv,128,128,device='cuda')*0.001
    state.load_initial(slots,initial)
    old=state.data.clone()
    inverse=torch.argsort(G._sh_index()).to('cuda')
    upper=(initial.view(torch.int32).reshape(n,hv,-1)>>16).to(torch.int16)
    old[:,:,:G.record_layout()['slot_lo']].view(torch.int16)[slots.long()]=upper[:,:,inverse]
    old_work=state.work.clone()
    q,k=(torch.randn(n,hk,128,device='cuda',dtype=torch.bfloat16)*0.1 for _ in range(2))
    v=torch.randn(n,hv,128,device='cuda',dtype=torch.bfloat16)*0.1
    a,b=(torch.randn(n,hv,device='cuda',dtype=torch.bfloat16)*0.1 for _ in range(2))
    A,dt=torch.zeros(hv,device='cuda'),torch.zeros(hv,device='cuda')
    before_out,after_out=torch.empty_like(v),torch.empty_like(v)
    old_decode=probe_extension().decode_before
    new_decode=G.extension().decode
    args=(q,k,v,a,b,A,dt)
    with torch.no_grad():
        old_call=lambda:old_decode(*args,old,slots,slots,before_out,G.SCALE,1,old_work,mapping)
        new_call=lambda:new_decode(*args,state.data,slots,slots,after_out,G.SCALE,1,state.work,mapping)
        for _ in range(70):
            old_call();new_call()
            assert bitwise_equal(before_out,after_out)
        graphs=[]
        for call in (old_call,new_call):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): call()
            graphs.append(graph)
        # Replay advances matching states; compare across another chunk boundary.
        for _ in range(70):
            graphs[0].replay();graphs[1].replay()
            assert bitwise_equal(before_out,after_out)
        timing={name:_time(graph) for name,graph in zip(('before_request_state','encoded_request_state'),graphs)}
        print(json.dumps({'case':'GDN decode','N':n,'hv':hv,'split':1,'us_per_step':timing,
                          'output_bitwise':'passed'}),flush=True)
        del graphs,graph
        torch.cuda.synchronize()
