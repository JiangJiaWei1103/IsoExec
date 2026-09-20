#!/usr/bin/env python3
"""Validate complete matched eight-rank timing evidence and report NLL ratios."""

import argparse
import math
import statistics
from pathlib import Path

from performance_common import read_json, write_json


def summarize_run(path):
    path = Path(path)
    if read_json(path / 'exit.json')['returncode'] != 0:
        raise ValueError(f'Run did not exit successfully: {path}')
    ranks = [read_json(path / f'rank{r}/summary.json') for r in range(8)]
    reference = ranks[0]['setup']
    common = ('variant', 'input_sha256', 'config_sha256', 'manifest_sha256', 'seed', 'placement',
              'microbatches_per_update', 'token_totals', 'loss', 'diagnostics', 'warmup_updates',
              'measured_updates', 'torch_threads', 'source_receipt_head', 'workspace_bytes',
              'harness_sha256', 'runtime_files_sha256')
    for rank, result in enumerate(ranks):
        setup = result['setup']
        if result['status'] != 'completed' or setup['rank'] != rank or setup['capture_hooks_installed']:
            raise ValueError('Incomplete rank or instrumented hot loop')
        if any(setup[key] != reference[key] for key in common):
            raise ValueError('Rank setup differs')
        if setup['dp_rank'] != rank // 4 or setup['tp_rank'] != rank % 4:
            raise ValueError('Unexpected native placement')
        if setup['valid_tokens'] != ranks[(rank // 4) * 4]['setup']['valid_tokens']:
            raise ValueError('TP peers used different token work')
        count = setup['measured_updates']
        if len(result['measured']) != count:
            raise ValueError('Missing measured updates')
        expected_updates = list(range(setup['warmup_updates'] + 1, setup['warmup_updates'] + count + 1))
        if [row['update'] for row in result['measured']] != expected_updates:
            raise ValueError('Measured update sequence differs')
        for row in result['measured']:
            if row['warmup'] or row['rank'] != rank or not row['success']:
                raise ValueError('Invalid measured row')
            if not all(math.isfinite(row[k]) for k in ('seconds', 'loss', 'grad_norm')) or row['seconds'] <= 0:
                raise ValueError('Invalid finite scalar or timing')
    critical = [max(r['measured'][i]['seconds'] for r in ranks) for i in range(reference['measured_updates'])]
    valid = sum(ranks[r]['setup']['valid_tokens'][i] for r in (0, 4)
                for i in range(reference['microbatches_per_update']))
    return {'path': str(path.resolve()), 'variant': reference['variant'], 'setup': reference,
            'global_valid_tokens_per_update': valid, 'critical_seconds': critical,
            'median_seconds': statistics.median(critical), 'min_seconds': min(critical),
            'max_seconds': max(critical), 'median_valid_tokens_per_second': valid / statistics.median(critical),
            'rank0_measured_losses': [r['loss'] for r in ranks[0]['measured']],
            'rank0_grad_norms': [r['grad_norm'] for r in ranks[0]['measured']]}


def compare_runs(paths, max_regression_percent):
    if not math.isfinite(max_regression_percent) or max_regression_percent < 0:
        raise ValueError('Regression budget must be finite and nonnegative')
    runs = [summarize_run(path) for path in paths]
    variants = {row['variant']: row for row in runs}
    if len(variants) != len(runs) or set(variants) != {'old-recorded', 'current-off', 'current-on'}:
        raise ValueError('Require exactly the first three distinct variants')
    old = variants['old-recorded']
    for row in runs:
        for key in ('input_sha256', 'config_sha256', 'seed', 'placement', 'microbatches_per_update',
                    'token_totals', 'loss', 'warmup_updates', 'measured_updates', 'torch_threads', 'harness_sha256'):
            if row['setup'][key] != old['setup'][key]:
                raise ValueError(f'Workload/config mismatch across variants: {key}')
        if row['global_valid_tokens_per_update'] != old['global_valid_tokens_per_update']:
            raise ValueError('Different total valid token work')
        row['median_regression_percent_vs_old'] = 100 * (row['median_seconds'] / old['median_seconds'] - 1)
    off, on = variants['current-off'], variants['current-on']
    if off['setup']['runtime_files_sha256'] != on['setup']['runtime_files_sha256']:
        raise ValueError('Current diagnostic on/off variants use different runtime source')
    return {'scope': 'Matched teacher-forced NLL/native-update isolation; full PPO parity unverified',
            'max_regression_percent': max_regression_percent,
            'current_off_nll_threshold_met': off['median_regression_percent_vs_old'] <= max_regression_percent,
            'diagnostic_incremental_median_seconds': on['median_seconds'] - off['median_seconds'],
            'production_parity_verified': False, 'runs': runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--max-regression-percent', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = compare_runs(args.run, args.max_regression_percent)
    write_json(args.out, report)
    print(f'Wrote matched NLL comparison to {args.out}; full PPO parity remains unverified')


if __name__ == '__main__':
    main()
