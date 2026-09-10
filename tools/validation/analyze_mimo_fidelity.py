"""Analyze saved native-HF / IsoExec logits and first-layer attention traces on CPU."""
import argparse
import json
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
hf = torch.load(a.out / 'hf-logits.pt', weights_only=True)
iso = torch.load(a.out / 'isoexec-logits.pt', weights_only=True)
diff = (hf - iso).abs()
receipt = {'max_abs': diff.max().item(), 'mean_abs': diff.mean().item(),
           'row_max': diff.amax(-1).tolist(), 'row_mean': diff.mean(-1).tolist(),
           'greedy_equal': int((hf.argmax(-1) == iso.argmax(-1)).sum()), 'rows': len(hf)}
(a.out / 'fidelity.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
r = {}
traces = {}
for side in ('hf', 'isoexec'):
    t = torch.load(a.out / f'{side}-trace.pt', weights_only=True)
    traces[side] = t
    tokens = t['q'].shape[0]
    q = t['rope.q'].view(tokens, 32, 128).transpose(0, 1)
    k = t['rope.k'].view(tokens, 8, 128).repeat_interleave(4, 1).transpose(0, 1)
    v = t['v'].view(tokens, 8, 128).repeat_interleave(4, 1).transpose(0, 1)
    for rounded in (False, True):
        scores = q @ k.transpose(1, 2)
        if rounded:
            scores = scores.to(torch.bfloat16).float()
        scores = scores * 128 ** -.5
        if rounded:
            scores = scores.to(torch.bfloat16).float()
        scores.masked_fill_(torch.ones(tokens, tokens, dtype=torch.bool).triu(1), float('-inf'))
        probs = scores.softmax(-1)
        if rounded:
            probs = probs.to(torch.bfloat16).float()
        result = (probs @ v).transpose(0, 1).reshape(tokens, -1).to(torch.bfloat16).float()
        error = (result - t['attn.core']).abs()
        r[f'{side}/rounded_scores={rounded}'] = {'max_abs': error.max().item(), 'mean_abs': error.mean().item()}
(a.out / 'attention-rounding.json').write_text(json.dumps(r, indent=2))
differences = {key: {'max_abs': float((value-traces['hf'][key]).abs().max()),
                     'mean_abs': float((value-traces['hf'][key]).abs().mean())}
               for key, value in traces['isoexec'].items() if key in traces['hf']}
(a.out / 'trace-differences.json').write_text(json.dumps(differences, indent=2))
print(json.dumps(r))
