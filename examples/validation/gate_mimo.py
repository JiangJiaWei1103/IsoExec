"""Real MiMo decoder: strict checkpoint load, packed-batch invariance, finite backward.

Run with CUDA_VISIBLE_DEVICES selecting an exclusively owned GPU and sourced bringup env.
"""
import argparse
import json
from pathlib import Path
import torch
from isoexec import build
from isoexec.runtimes.eager.host import install_trainer_kernels
from isoexec.schema import Axis, Placement, SequenceContext

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
install_trainer_kernels(a.model)
axis = Axis(1, 0, None)
placement = Placement(tp=axis, ep=axis, dp=axis, pp=axis, etp=axis, cp=axis, side='trainer', leaves=8)
m = build(a.model, host='eager', placement=placement, device='cuda')

def score(ids, lengths):
    ids = torch.tensor(ids, device='cuda', dtype=torch.long)
    positions = torch.cat([torch.arange(n, device='cuda') for n in lengths])
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), device='cuda', dtype=torch.int32)
    seq = SequenceContext(positions, cu, max(lengths))
    return m.compute_logits(m(m.embed_input_ids(ids), seq).hidden)

with torch.no_grad():
    solo = score([151643, 9707, 11, 14990, 0], [5])
    packed = score([151643, 9707, 11, 14990, 0, 151643, 42, 43], [5, 3])[:5]
    equal = torch.equal(solo, packed)
    error = float((solo - packed).abs().max())
assert equal, f'batch invariance failed: {error}'
logits = score([151643, 9707, 11, 14990, 0], [5])
loss = m.compute_logprobs(logits, torch.tensor([9707, 11, 14990, 0, 151645], device='cuda')).neg().mean()
loss.backward()
grads = [p.grad for p in m.parameters() if p.grad is not None]
assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
receipt = dict(model=a.model, batch_equal=equal, max_abs=error, loss=float(loss.detach()),
               gradients=len(grads), parameters=sum(1 for _ in m.parameters()),
               peak_memory_bytes=torch.cuda.max_memory_allocated())
Path(a.output).write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
