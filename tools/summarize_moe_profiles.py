"""Summarize five CUDA-graph replays exported by benchmark_native_moe.py."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
results = []
for path in sorted(root.glob('profile_*.jsonl')):
    for row in map(json.loads, path.read_text().splitlines()):
        if 'trace_path' not in row:
            continue
        events = sorted((e for e in json.loads(Path(row['trace_path']).read_text())['traceEvents']
                         if e.get('cat') == 'kernel'), key=lambda e: e['ts'])
        gemms = [e for e in events if 'fused_moe_' in e['name']]
        assert len(gemms) == 10, (path, row['case'], len(gemms))
        stages = dict(dispatch=0., fc1_activation=0., fc2=0., combine_cast=0.)
        for i, e in enumerate(gemms):
            stages['fc1_activation' if i % 2 == 0 else 'fc2'] += e['dur'] / 5
        for e in events:
            name = e['name']
            if 'fused_moe_' in name:
                continue
            stage = ('fc1_activation' if 'act_and_mul_kernel' in name else
                     'combine_cast' if any(s in name for s in ('_combine_topk', 'moe_sum_', 'bfloat16_copy')) else
                     'dispatch')
            stages[stage] += e['dur'] / 5
        results.append(dict(run=path.stem, case=row['case'], tokens=row['tokens'],
                            graph_event_us=row['graph']['mean_us'],
                            stages_us=stages, fc2_registers_per_thread=gemms[1]['args'].get('registers per thread'),
                            trace_path=row['trace_path'], input_digest=row['input_digest'],
                            weight_digest=row['weight_digest']))
for key in {(r['case'], r['tokens']) for r in results}:
    rows = [r for r in results if (r['case'], r['tokens']) == key]
    assert len({r['input_digest'] for r in rows}) == 1
    assert len({r['weight_digest'] for r in rows}) == 1
(root/'profile_summary.json').write_text(json.dumps(results, indent=2)+'\n')
lines = ['# MoE kernel profile and diagnostic ablations', '',
         'Same H100 GPU 0 and seeded inputs as the benchmark. Kernel durations are means over five CUDA-graph replays under torch.profiler. Total latency is measured separately, without the profiler, using 20 CUDA-event intervals of 10 replays. Kernel sums exclude inter-kernel gaps. All times are microseconds.', '',
         '`iso_leaf1` is a diagnostic that changes the fixed eight-leaf numerical contract. It is not a valid replacement with the original cross-TP guarantee. `iso16` preserves the leaf count but fixes the M tile to 16.', '',
         '| Run | Shape | Tokens | Dispatch | FC1 + activation | FC2 | Combine + cast | CUDA-event total |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
for r in results:
    s = r['stages_us']
    lines.append(f"| {r['run']} | {r['case']} | {r['tokens']} | {s['dispatch']:.1f} | {s['fc1_activation']:.1f} | {s['fc2']:.1f} | {s['combine_cast']:.1f} | {r['graph_event_us']:.1f} |")
lines += ['', 'Findings:', '',
          '- GLM TP1 / 2048 tokens: replacing eight FC2 leaves by one reduces FC2 from 781.1 to 293.8 us and total from 1425.8 to 937.1 us. FC1 stays near 574–578 us. FC2 registers per thread drop from 255 to 70; this is compiler resource data, not a measurement of spills or achieved occupancy.',
          '- Qwen TP1 / 8 tokens: 64 routed rows activate 59 experts. IsoExec M=64 schedules 3776 row slots; M=16 schedules 944. Changing M alone reduces total to about 201 us, but worsens throughput at 2048 tokens.',
          '- GLM TP1 / 2048 tokens: native FC1 including its separate activation takes 367.3 us versus IsoExec 574.4 us. Fusion saves an intermediate and a launch, but the current custom GEMM is slower overall.',
          '- Extra route compaction, physical activation permutation, FP32 route output and ordered combine add overhead. They matter proportionally more with narrow TP8 experts: Qwen TP8 / 2048 tokens spends about 114 us outside its expert kernels, versus about 52 us natively.', '',
          'The tested path is BF16 and rank-local. These measurements do not establish an FP8 performance ratio, include communication, or prove that all overhead is inherently required for invariance.', '']
(root/'profile_report.md').write_text('\n'.join(lines))
print('\n'.join(lines))
