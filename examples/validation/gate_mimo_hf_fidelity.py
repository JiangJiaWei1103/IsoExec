"""Compare real-checkpoint BF16 logits to native HF in a separate, unpatched process.

Run --side hf first and --side isoexec second, using the same output directory.
This is a semantic diagnostic, not the exact cross-runtime IsoExec certificate.
"""
import argparse
import json
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument('--side', choices=['hf', 'isoexec'], required=True)
p.add_argument('--model', required=True)
p.add_argument('--hf-attention', choices=['eager', 'sdpa'], default='sdpa')
p.add_argument('--out', required=True)
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
ids = torch.tensor([151643, 9707, 11, 14990, 0], device='cuda')
trace = {}
def record(name, tensor):
    trace[name] = tensor.detach().reshape(5, -1).float().cpu()

if a.side == 'hf':
    from transformers import Qwen2Config, Qwen2ForCausalLM
    raw = json.loads((Path(a.model) / 'config.json').read_text())
    cfg = Qwen2Config(**{k: v for k, v in raw.items() if k not in ('model_type', 'architectures', 'auto_map')})
    cfg._attn_implementation = a.hf_attention
    m = Qwen2ForCausalLM.from_pretrained(a.model, config=cfg, dtype=torch.bfloat16, device_map='cuda').eval()
    for index, layer in enumerate(m.model.layers):
        layer.register_forward_hook(lambda mod, args, result, i=index: record(f'layer.{i}.out', result))
    layer = m.model.layers[0]
    for name, module in [('embed', m.model.embed_tokens), ('attn.pre_norm', layer.input_layernorm),
                         ('q', layer.self_attn.q_proj), ('k', layer.self_attn.k_proj), ('v', layer.self_attn.v_proj),
                         ('attn.sublayer', layer.self_attn.o_proj), ('mlp.pre_norm', layer.post_attention_layernorm),
                         ('mlp.gate', layer.mlp.gate_proj), ('mlp.up', layer.mlp.up_proj),
                         ('mlp.sublayer', layer.mlp.down_proj), ('final_norm', m.model.norm)]:
        module.register_forward_hook(lambda mod, args, result, name=name: record(name, result))
    layer.self_attn.o_proj.register_forward_pre_hook(lambda mod, args: record('attn.core', args[0]))
    layer.mlp.down_proj.register_forward_pre_hook(lambda mod, args: record('mlp.act', args[0]))
    m.model.rotary_emb.register_forward_hook(lambda mod, args, result: (record('rope.cos', result[0]), record('rope.sin', result[1])) and None)
    with torch.no_grad():
        logits = m(ids.unsqueeze(0)).logits[0].float().cpu()
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    q = trace['q'].to('cuda', dtype=torch.bfloat16).view(1,5,32,128).transpose(1,2)
    k = trace['k'].to('cuda', dtype=torch.bfloat16).view(1,5,8,128).transpose(1,2)
    cos, sin = (trace[f'rope.{n}'].to('cuda', dtype=torch.bfloat16).unsqueeze(0) for n in ('cos','sin'))
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    record('rope.q', q.transpose(1,2)); record('rope.k', k.transpose(1,2))
    torch.save(trace, out / 'hf-trace.pt')
    torch.save(logits, out / 'hf-logits.pt')
else:
    from isoexec import build
    from isoexec.runtimes.eager.host import install_trainer_kernels
    from isoexec.schema import Axis, Placement, SequenceContext
    install_trainer_kernels(a.model)
    axis = Axis(1, 0, None)
    placement = Placement(tp=axis, ep=axis, dp=axis, pp=axis, etp=axis, cp=axis, side='trainer', leaves=8)
    m = build(a.model, host='eager', placement=placement, device='cuda')
    for index, layer in enumerate(m.lm.layers):
        layer.trace = lambda stage, tensor, i=index: record(f'layer.{i}.out' if stage == 'out' else stage, tensor) if i == 0 or stage == 'out' else None
    mixer = m.lm.layers[0].mixer
    original_rope, original_core = mixer.rope, mixer.core
    def traced_rope(q, k, *args, **kwargs):
        record('q', q); record('k', k)
        q, k = original_rope(q, k, *args, **kwargs)
        record('rope.q', q); record('rope.k', k)
        return q, k
    def traced_core(q, k, v, *args, **kwargs):
        record('v', v)
        result = original_core(q, k, v, *args, **kwargs)
        record('attn.core', result)
        return result
    mixer.rope, mixer.core = traced_rope, traced_core
    mlp = m.lm.layers[0].mlp
    original_act = mlp.act
    def traced_act(gate, up):
        record('mlp.gate', gate); record('mlp.up', up)
        result = original_act(gate, up)
        record('mlp.act', result)
        return result
    mlp.act = traced_act
    seq = SequenceContext(torch.arange(5, device='cuda'), torch.tensor([0, 5], device='cuda', dtype=torch.int32), 5)
    with torch.no_grad():
        embeddings = m.embed_input_ids(ids)
        record('embed', embeddings)
        hidden = m(embeddings, seq).hidden
        record('final_norm', hidden)
        logits = m.compute_logits(hidden).cpu()
    torch.save(trace, out / 'isoexec-trace.pt')
    if (out / 'hf-trace.pt').exists():
        baseline = torch.load(out / 'hf-trace.pt', weights_only=True)
        differences = {key: {'max_abs': float((value-baseline[key]).abs().max()),
                             'mean_abs': float((value-baseline[key]).abs().mean()),
                             'reference_abs_max': float(baseline[key].abs().max())}
                       for key, value in trace.items() if key in baseline}
        (out / 'trace-differences.json').write_text(json.dumps(differences, indent=2))
    torch.save(logits, out / 'isoexec-logits.pt')
    expected = torch.load(out / 'hf-logits.pt', weights_only=True)
    error = (logits - expected).abs()
    receipt = dict(max_abs=float(error.max()), mean_abs=float(error.mean()),
                   row_max=error.amax(-1).tolist(), row_mean=error.mean(-1).tolist(),
                   rms=float(error.square().mean().sqrt()),
                   greedy_equal=int((logits.argmax(-1) == expected.argmax(-1)).sum()), rows=5,
                   hf_logit_abs_max=float(expected.abs().max()), torch_version=torch.__version__)
    (out / 'fidelity.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))
