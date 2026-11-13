"""Component-only core timing; the opt-in remains disabled by default until GPU qualification."""

import json
import os
import statistics

import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests.test_decode_late_gpu import FLAG, _case, _state


def timing(graph):
    for _ in range(4):graph.replay()
    samples=[]
    for _ in range(5):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(32):graph.replay()
        end.record();end.synchronize()
        samples.append(begin.elapsed_time(end)*1000/32)
    return statistics.median(samples)


@torch.no_grad()
def main():
    rows=[]
    for n,hv in ((1,12),(176,12),(219,12),(400,8),(493,8)):
        for layout in ("compact","scrambled"):
            args,slots,mapping,_,_,capacity,count=_case(n,4,hv,padding=False)
            if layout=="compact":
                slots.copy_(torch.arange(1,n+1,device="cuda",dtype=torch.int32))
                mapping[slots.long()]=torch.arange(1,n+1,device="cuda",dtype=torch.int32)
            states=[_state(capacity,hv,count,mapping) for _ in range(2)]
            graphs,outputs=[],[]
            for enabled,state in zip((False,True),states):
                os.environ[FLAG]=str(int(enabled))
                for _ in range(3):G.decode(*args,state,slots)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):out=G.decode(*args,state,slots)
                graphs.append(graph);outputs.append(out)
            for graph in graphs:graph.replay()
            assert bitwise_equal(*outputs)
            result={"N":n,"hv":hv,"slot_layout":layout,"gpu":torch.cuda.get_device_name(),
                    "median_of_5_mean32_us":dict(zip(("early","late"),map(timing,graphs))),
                    "component_only":True,"default_enabled":False}
            rows.append(result);print(json.dumps(result),flush=True)
    print("RESULT_JSON="+json.dumps(rows),flush=True)


if __name__=="__main__":main()
