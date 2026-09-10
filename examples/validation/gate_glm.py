"""Real GLM decoder strict load, batch equality, and first-layer backward gate.

Full 30B parameter gradients exceed a single H100 alongside weights; this gate
certifies inference for all layers and backward for the real dense first layer.
Run with exclusively assigned CUDA_VISIBLE_DEVICES and the sourced core env.
"""
import argparse
import json
from pathlib import Path

import torch

from isoexec import build
from isoexec.runtimes.eager.host import install_trainer_kernels
from isoexec.schema import Axis, Placement, SequenceContext


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    install_trainer_kernels(args.model)
    axis = Axis(1, 0, None)
    placement = Placement(tp=axis, ep=axis, dp=axis, pp=axis, etp=axis, cp=axis, side='trainer', leaves=8)
    model = build(args.model, host='eager', placement=placement, device='cuda')
    print('GLM model loaded', flush=True)

    def seq(lengths):
        return SequenceContext(torch.cat([torch.arange(n, device='cuda') for n in lengths]),
            torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), device='cuda', dtype=torch.int32), max(lengths))

    def score(ids, lengths):
        x = model.embed_input_ids(torch.tensor(ids, device='cuda'))
        return model.compute_logits(model(x, seq(lengths)).hidden)

    ids = [151331, 151333, 198, 9707, 11]
    with torch.no_grad():
        solo = score(ids, [5])
        packed = score(ids + [151331, 42, 43], [5, 3])[:5]
    assert torch.isfinite(solo).all()
    equal = torch.equal(solo.contiguous().view(torch.int32), packed.contiguous().view(torch.int32))
    error = float((solo - packed).abs().max())
    assert equal, f'GLM batch invariance failed: {error}'
    print('GLM full decoder batch invariance passed', flush=True)
    gradient_counts = []
    for first in model.lm.layers[:2]:
        x = model.embed_input_ids(torch.tensor(ids, device='cuda')).detach().requires_grad_()
        out = first(x, seq([5]))
        out.float().square().mean().backward()
        grads = [p.grad for p in first.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert x.grad is not None and torch.isfinite(x.grad).all()
        gradient_counts.append(len(grads))
        first.zero_grad(set_to_none=True)
    receipt = dict(model=args.model, batch_equal=equal, max_abs=error, full_decoder_inference=True,
                   backward_scope='real dense and first MoE layer including absorbed MLA', gradients=gradient_counts,
                   parameters=sum(1 for _ in model.parameters()), peak_memory_bytes=torch.cuda.max_memory_allocated())
    Path(args.output).write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
