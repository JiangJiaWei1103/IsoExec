"""Summarize the paired SM90/native serving benchmark receipts."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
names = ['sm90', 'isoexec', 'triton', 'cutlass']
tables = {}
metadata = {}
for name in names:
    records = [json.loads(s) for s in (root/f'{name}.jsonl').read_text().splitlines()]
    metadata[name] = records[0]['metadata']
    failures = [r for r in records[1:] if 'error' in r]
    assert not failures, (name, failures)
    tables[name] = {(r['case'], r['tokens']): r for r in records[1:]}
assert all(set(t) == set(tables['sm90']) for t in tables.values())
assert len({m['gpu_uuid'] for m in metadata.values()}) == 1
rows = []
for key, sm in tables['sm90'].items():
    peers = [t[key] for t in tables.values()]
    assert len({r['input_digest'] for r in peers}) == 1
    assert len({r['weight_digest'] for r in peers}) == 1
    assert all(r.get('graph_vs_eager_max_abs', 0) == 0 for r in peers)
    native = min(['triton', 'cutlass'], key=lambda n: tables[n][key]['graph']['mean_us'])
    row = dict(case=key[0], tokens=key[1], native_backend=native,
               **{n+'_us': tables[n][key]['graph']['mean_us'] for n in names})
    row['native_us'] = row[native+'_us']
    row['sm90_over_native'] = row['sm90_us']/row['native_us']
    row['old_over_sm90'] = row['isoexec_us']/row['sm90_us']
    rows.append(row)
with (root/'comparison.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ratios = [r['sm90_over_native'] for r in rows]
summary = dict(cases=len(rows), sm90_native_wins=sum(r < 1 for r in ratios),
               sm90_native_ratio_min=min(ratios), sm90_native_ratio_max=max(ratios),
               sm90_native_ratio_geomean=statistics.geometric_mean(ratios),
               old_over_sm90_geomean=statistics.geometric_mean(r['old_over_sm90'] for r in rows),
               max_reference_relative_rmse={n:max(r['reference_relative_rmse'] for r in t.values()) for n,t in tables.items()},
               max_graph_cv={n:max(r['graph']['std_us']/r['graph']['mean_us'] for r in t.values()) for n,t in tables.items()})
(root/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
lines = ['# SM90 versus native serving MoE — 2026-09-15', '',
         f"{len(rows)} paired cases. SM90/native mean-time ratio: {min(ratios):.3f}–{max(ratios):.3f}; geometric mean {summary['sm90_native_ratio_geomean']:.3f}. SM90 wins {summary['sm90_native_wins']} cases. Old IsoExec / SM90 geometric-mean ratio: {summary['old_over_sm90_geomean']:.3f}.", '',
         '## Method', '',
         '- All four backends run sequentially on the same H100 80GB GPU 1. GPU 0 was occupied by unrelated work. Clocks are not locked.',
         '- BF16 activations/weights and FP32 route probabilities, with identical deterministic randomized inputs and matching input/weight-sample hashes across all backends.',
         '- Qwen3.5-35B-A3B: E=256, H=2048, full I=512, top-k=8, TP=1/4/8. GLM-4.7-Flash: E=64, H=2048, full I=1536, top-k=4, TP=1/2/4. Local leaves=8/TP; local intermediate=I/TP. Each case uses tokens=1/8/32/128/512/2048. All experts are rank-local.',
         '- Timed scope: precomputed top-k IDs/probabilities through route planning, dispatch, expert kernels, ordered/native combine and BF16 output. Router projection/top-k selection, shared experts, inter-GPU communication, weight conversion, compilation and tuning are excluded.',
         '- 20 CUDA-event rounds, each containing 10 CUDA-graph replays, after warmup. Reported mean microseconds per invocation. Raw JSONL also retains eager timing and all round samples.',
         '- SM90 calls moe_sm90.moe, rebuilding the route plan inside every invocation. It retains the rounded leaf tree and defines its own arithmetic identity. Old IsoExec uses its fused Triton engine binding with M=64 and the same leaf counts.',
         '- Native Triton uses the previously selected configurations from the shipped default plus nine candidates. Native CUTLASS uses the saved FlashInfer autotuned tactics. Both native paths are rerun on this GPU, with batch-invariant mode disabled. The faster measured candidate is the native comparator; this is not a claim of global optimality.',
         '- Every output is checked finite; two tokens/case are checked against independent FP32 algebra. Eager and graph outputs match exactly within each backend. Bitwise agreement across implementations is not expected.', '',
         '- Cases with initial graph timing coefficient of variation above 2.5% were rerun once. Their complete new 20-round mean replaces the initial mean, without sample filtering. Initial receipts and retry receipts are retained separately. See timing-reruns.json.',
         '- The standalone and integration correctness suite passed all 51 tests on idle H100 GPU 2. Kernel and Python implementation sources were unchanged during the benchmark; README.md and qualification metadata were edited concurrently and do not affect the measured code.', '',
         '## Results (mean microseconds)', '',
         '| Shape | Tokens | Native best | Triton | CUTLASS | Old IsoExec | SM90 | SM90/native |',
         '|---|---:|---|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f"| {r['case']} | {r['tokens']} | {r['native_backend']} | {r['triton_us']:.2f} | {r['cutlass_us']:.2f} | {r['isoexec_us']:.2f} | {r['sm90_us']:.2f} | {r['sm90_over_native']:.3f} |")
lines += ['', '## Summary and environment', '', '```json', json.dumps(summary, indent=2), '```', '',
          '```json', json.dumps(metadata, indent=2), '```', '',
          'Raw data: sm90.jsonl, isoexec.jsonl, triton.jsonl, cutlass.jsonl. Source snapshots are under source/; source-hashes.json records the SM90 source at start. See validation.log for the separately run correctness suite.', '']
(root/'report.md').write_text('\n'.join(lines))
print(json.dumps(summary, indent=2))
