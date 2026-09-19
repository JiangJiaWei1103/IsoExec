"""Summarize benchmark_native_moe.py JSONL receipts; no GPU work."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

root=Path(sys.argv[1])
names=['isoexec','isoexec_m16','triton','cutlass']
tables={}
metadata={}
failures=[]
for name in names:
    path=root/f'{name}.jsonl'
    if not path.exists(): continue
    records=list(map(json.loads,path.read_text().splitlines()))
    metadata[name]=records[0]['metadata']
    tables[name]={(r['case'],r['tokens']):r for r in records[1:] if 'graph' in r and 'error' not in r}
    failures += [dict(backend=name,**r) for r in records[1:] if 'error' in r]

rows=[]
for key,ix in tables['isoexec'].items():
    nat=[(n,tables[n][key]) for n in ['triton','cutlass'] if key in tables.get(n,{})]
    if not nat: continue
    native_name,native=min(nat,key=lambda x:x[1]['graph']['mean_us'])
    peers=[(n,t[key]) for n,t in tables.items() if key in t]
    for n,r in peers:
        assert r['input_digest']==ix['input_digest'], (key,n,'inputs differ')
        assert r['weight_digest']==ix['weight_digest'], (key,n,'weights differ')
    row=dict(case=key[0],tokens=key[1],experts=ix['experts'],hidden=ix['hidden'],
             intermediate_local=ix['intermediate_local'],tp=ix['tp'],topk=ix['topk'],
             native_backend=native_name,native_us=native['graph']['mean_us'],
             isoexec_us=ix['graph']['mean_us'],
             isoexec_m16_us=tables['isoexec_m16'][key]['graph']['mean_us'],
             triton_us=tables['triton'][key]['graph']['mean_us'],
             cutlass_us=tables.get('cutlass',{}).get(key,{}).get('graph',{}).get('mean_us'))
    row['isoexec_over_native']=row['isoexec_us']/row['native_us']
    row['isoexec_m16_over_native']=row['isoexec_m16_us']/row['native_us']
    rows.append(row)

with (root/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
ratio=[r['isoexec_over_native'] for r in rows]
summary=dict(cases=len(rows),ratio_min=min(ratio),ratio_max=max(ratio),
             ratio_geomean=math.exp(statistics.mean(map(math.log,ratio))),
             native_wins={n:sum(r['native_backend']==n for r in rows) for n in ['triton','cutlass']},
             errors=failures)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

# A CPU-only check of saved samples: shrinking M must preserve IsoExec bits.
import torch
sample_equal=[]
for r in rows:
    stem=f"{r['case']}_t{r['tokens']}_sample.pt"
    a=torch.load(root/f'isoexec_{stem}',map_location='cpu',weights_only=True)['output']
    b=torch.load(root/f'isoexec_m16_{stem}',map_location='cpu',weights_only=True)['output']
    sample_equal.append(torch.equal(a,b))
assert all(sample_equal), 'M16 changed sampled IsoExec outputs'

lines=['# IsoExec versus native vLLM BF16 MoE — H100, 2026-09-14','',
       f"IsoExec default is **{min(ratio):.2f}–{max(ratio):.2f}× slower** than the fastest measured native candidate across {len(rows)} cases (geometric-mean ratio {summary['ratio_geomean']:.2f}×).",'',
       '## Measurement','',
       '- One NVIDIA H100 80GB HBM3, GPU 0, for every final measurement. Native tuning and cold compilation used other idle GPUs; final timing was repeated on GPU 0. GPU clocks were not locked.',
       '- BF16 inputs and weights, FP32 routing probabilities. This compares the supported IsoExec precision to native BF16, not native FP8/FP4.',
       '- Identical deterministic randomized weights, activations, expert IDs and routing weights for each paired case; input and weight-sample SHA-256 receipts match across backends.',
       '- Timed scope: already selected top-k routes → route preparation/permutation → expert MLP → combine → BF16 rank-local output. Excludes router GEMM/top-k, shared expert, inter-GPU communication, weight-layout conversion, JIT compilation and tuning.',
       '- Production local shapes read from the installed Qwen3.5-35B-A3B-Base and GLM-4.7-Flash config.json files. TP means the intermediate width is divided by TP; all experts are local (EP=1). This is not an end-to-end multi-GPU TP benchmark.',
       '- 10 eager warmups, additional capture warmup, then 10 graph warmups. Each of 20 timed rounds encloses 10 CUDA-graph replays in CUDA start/end events; reported means are microseconds per invocation. Raw JSONL also contains 20 single-call eager event samples, which include Python launch gaps.',
       '- Native vLLM batch-invariant mode is disabled. IsoExec batch-invariant mode is enabled in a separate process; no global ATen overrides contaminate native measurements.',
       '- Native Triton: shipped configuration plus nine tile/pipeline candidates, timed on the same randomized data; the selected candidate was remeasured on GPU 0. This is a bounded tuning sweep, not a claim of a globally optimal kernel.',
       '- FlashInfer CUTLASS: native vLLM import wrapper, native gate/up weight-layout transform, FlashInfer autotuning before timing. Best native means the faster measured Triton/CUTLASS result for that shape.',
       '- IsoExec: actual engine_expert_mlp_fused binding plus production fused ordered combine and BF16 boundary cast. Fused FC1 epilogue, fused block-map and in-kernel FC2 leaf tree are explicitly enabled; no fallback was permitted. Default BLOCK_M=64 and optional fixed BLOCK_M=16 are both reported.',
       '- All outputs are finite. Two tokens per case are checked against independent FP32 MoE algebra; differences reflect each path\'s rounding. All saved M16 versus default IsoExec samples are bitwise equal. Native and IsoExec are not expected to be bitwise equal to each other.', '',
       '## Production shapes','',
       '| Model | Experts | Hidden | Full expert intermediate | Top-k | TP widths tested |',
       '|---|---:|---:|---:|---:|---|',
       '| Qwen3.5-35B-A3B | 256 | 2048 | 512 | 8 | 1, 4, 8 |',
       '| GLM-4.7-Flash | 64 | 2048 | 1536 | 4 | 1, 2, 4 |','',
       '## Results: CUDA-graph mean µs per call','',
       '| Shape | Tokens | Native best | Triton | CUTLASS | IsoExec default | IsoExec M16 | Default/native |',
       '|---|---:|---|---:|---:|---:|---:|---:|']
for r in rows:
    fi='—' if r['cutlass_us'] is None else f"{r['cutlass_us']:.2f}"
    lines.append(f"| {r['case']} | {r['tokens']} | {r['native_backend']} | {r['triton_us']:.2f} | {fi} | {r['isoexec_us']:.2f} | {r['isoexec_m16_us']:.2f} | {r['isoexec_over_native']:.2f}× |")
lines += ['', 'The M16 setting is fixed for the process: choosing it only for favorable batches would not represent the measured deployment setting. It often helps decode and costs more at large token counts.', '',
          '## Interpretation','',
          'IsoExec does use grouped expert GEMMs. Its additional contract fixes reduction/rounding behavior: K=32 accumulation tiles, BF16 rounding points inside the fused FC1 epilogue, an FC2 leaf tree with 8/TP local leaves, and ascending-expert FP32 combination. The native paths can select different tiles and use their native rounding/reduction scheme. These are plausible contributors to the measured gap; this benchmark does not separately attribute their costs.', '',
          '## Environment','', '```json',json.dumps(metadata,indent=2),'```','',
          '## Reproduction','',
          'Use tools/benchmark_native_moe.py in the IsoExec checkout. Run each final backend sequentially on CUDA_VISIBLE_DEVICES=0 with the same output directory. First run Triton with --tune-triton; pass that JSONL with --configs-from for the final Triton run. Run IsoExec once normally and once with --iso-block-m 16. Run CUTLASS with --backend cutlass. All generated state is placed beneath the output directory. Then run tools/summarize_native_moe.py OUTPUT_DIRECTORY.', '',
          'Raw measurements: isoexec.jsonl, isoexec_m16.jsonl, triton.jsonl, cutlass.jsonl. Native tuning: triton_tuning.jsonl. Per-round samples and standard deviations are preserved.']
if failures:
    lines += ['', '## Failed native candidates','', '```json',json.dumps(failures,indent=2),'```']
(root/'report.md').write_text('\n'.join(lines)+'\n')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
for ax,case in zip(axes.flat,dict.fromkeys(r['case'] for r in rows)):
    rr=[r for r in rows if r['case']==case]
    for field,label in [('native_us','Fastest measured native'),('isoexec_us','IsoExec default'),('isoexec_m16_us','IsoExec M16')]:
        ax.plot([r['tokens'] for r in rr],[r[field] for r in rr],marker='o',label=label)
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_title(case.replace('_',' '))
    ax.set_xlabel('Tokens');ax.set_ylabel('Mean GPU time (µs)');ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8)
fig.suptitle('BF16 rank-local MoE on H100 · CUDA events · 20 rounds × 10 graph replays')
fig.savefig(root/'comparison.png',dpi=180)
print(json.dumps(summary,indent=2))
