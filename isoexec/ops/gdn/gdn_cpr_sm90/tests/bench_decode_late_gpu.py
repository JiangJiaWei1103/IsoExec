"""Component-only core timing; the opt-in remains disabled by default until GPU qualification."""

import json
import os
import statistics

import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests.test_decode_late_gpu import FLAG, _case, _state


def prefix_lengths(n, mixed):
    if n < 1:
        raise ValueError("positive request count required")
    # Multiplication by 17 permutes all 64 positions. The compact/scrambled
    # address experiment must not silently also sort requests by their pos.
    return [1+(17*i)%64 for i in range(n)] if mixed else [64]*n


def initialize(args, states, slots, lengths):
    q,k,v,a,b,A,dt=args
    cu_cpu=torch.tensor([0,*torch.tensor(lengths).cumsum(0).tolist()],dtype=torch.int32)
    total=int(cu_cpu[-1])
    packed=[torch.randn((total,*x.shape[1:]),device=x.device,dtype=x.dtype)*.1 for x in (q,k,v,a,b)]
    G.prefill(*packed,A,dt,cu_cpu.cuda(),state=states[0],slot_in=torch.full_like(slots,-1),
              slot_out=slots,cu_seqlens_cpu=cu_cpu)
    for state in states[1:]:
        state.data.copy_(states[0].data)
        state.work.copy_(states[0].work)


def timing(graph):
    for _ in range(4):graph.replay()
    samples=[]
    for _ in range(5):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        # A 20/32-step window can miss the j63 resync. Every sample covers a
        # complete cycle, for both synchronized and mixed request positions.
        for _ in range(64):graph.replay()
        end.record();end.synchronize()
        samples.append(begin.elapsed_time(end)*1000/64)
    return statistics.median(samples)


@torch.no_grad()
def main():
    torch.manual_seed(463846)
    rows=[]
    for n,hv in ((1,12),(176,12),(219,12),(400,8),(493,8)):
        for layout in ("compact","scrambled"):
            for mixed in (False,True):
                args,slots,mapping,_,_,capacity,count=_case(n,4,hv,padding=False)
                if layout=="compact":
                    slots.copy_(torch.arange(1,n+1,device="cuda",dtype=torch.int32))
                    mapping[slots.long()]=torch.arange(1,n+1,device="cuda",dtype=torch.int32)
                states=[_state(capacity,hv,count,mapping) for _ in range(2)]
                lengths=prefix_lengths(n,mixed)
                initialize(args,states,slots,lengths)
                graphs,outputs=[],[]
                for enabled,state in zip((False,True),states):
                    os.environ[FLAG]=str(int(enabled))
                    for _ in range(3):G.decode(*args,state,slots)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):out=G.decode(*args,state,slots)
                    graphs.append(graph);outputs.append(out)
                for graph in graphs:graph.replay()
                assert bitwise_equal(*outputs)
                times=dict(zip(("early","late"),map(timing,graphs)))
                assert bitwise_equal(*outputs)
                assert bitwise_equal(states[0].data,states[1].data)
                assert bitwise_equal(states[0].work,states[1].work)
                result={"N":n,"hv":hv,"slot_layout":layout,"mixed_positions":mixed,
                        "initial_pos_mod_64_counts":[sum(length%64==j for length in lengths) for j in range(64)],
                        "gpu":torch.cuda.get_device_name(),"median_of_5_mean64_us":times,
                        "split":G.choose_decode_split(n,hv),
                        "late_selected":G.choose_decode_split(n,hv)==1,
                        "component_only":True,"default_enabled":False}
                rows.append(result);print(json.dumps(result),flush=True)
    print("RESULT_JSON="+json.dumps(rows),flush=True)


if __name__=="__main__":main()
