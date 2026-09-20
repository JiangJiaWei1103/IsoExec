#!/usr/bin/env python3
"""Freeze recorded packing and the first three A/B source manifests; no runtime imports."""

import argparse
import json
from pathlib import Path

from performance_common import (
    check_files,
    digest,
    external,
    positive,
    read_json,
    validate_inputs,
    write_json,
)


def pack(rows, totals, dp):
    batches = []
    for micro, total in enumerate(totals):
        joined, lengths, selected = [], [], []
        for index, row in enumerate(rows):
            if index < micro * 2 or index % 2 != dp:
                continue
            sequence = row['prompt_token_ids'] + row['output_token_ids']
            if not sequence:
                raise ValueError('Empty recorded request')
            take = min(len(sequence), total - len(joined))
            joined.extend(sequence[:take])
            lengths.append(take)
            selected.append({'line': index, 'taken': take, 'available': len(sequence),
                             'request_id': row.get('request_id')})
            if len(joined) == total:
                break
        if len(joined) != total:
            raise ValueError(f'Not enough recorded tokens for DP{dp}, micro {micro}')
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)
        batches.append({'token_ids': joined, 'lengths': lengths, 'cu_seqlens': cu,
                        'masked_positions': [n - 1 for n in cu[1:]],
                        'valid_tokens': total - len(lengths), 'padding_tokens': 0,
                        'max_seqlen': max(lengths), 'selected_requests': selected})
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recorded-requests', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--old-receipt', type=Path, required=True)
    parser.add_argument('--current-receipt', type=Path, required=True)
    parser.add_argument('--token-totals', type=positive, nargs='+', default=[20480, 21504])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = external(args.out)
    if out.exists():
        raise ValueError('Input/manifest output must be new')
    config = read_json(args.config)
    checkpoint = Path(config['trainer']['policy']['model']['path']).resolve()
    model_config = read_json(checkpoint / 'config.json')
    vocab = model_config.get('text_config', model_config)['vocab_size']
    before = args.recorded_requests.stat()
    rows = []
    available = [[0] * len(args.token_totals) for _ in range(2)]
    with args.recorded_requests.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if any(not isinstance(row.get(key), list) for key in ('prompt_token_ids', 'output_token_ids')):
                raise ValueError('Invalid recorded request token fields')
            rows.append(row)
            dp = index % 2
            for micro in range(len(args.token_totals)):
                if index >= micro * 2:
                    available[dp][micro] += len(row['prompt_token_ids']) + len(row['output_token_ids'])
            if all(available[dp][micro] >= total for dp in range(2)
                   for micro, total in enumerate(args.token_totals)):
                break
    request_hash = digest(args.recorded_requests)
    after = args.recorded_requests.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Recorded requests changed while reading')
    weights = sorted(checkpoint.glob('*.safetensors'))
    if not weights:
        raise ValueError('Expected a saved HF safetensors checkpoint')
    metadata = [checkpoint / 'config.json', *sorted(checkpoint.glob('*.index.json'))]
    inputs = {'schema': 1, 'loss': 'teacher-forced-nll', 'seed': config['trainer']['seed'],
              'token_totals': args.token_totals, 'vocab_size': vocab,
              'config_sha256': digest(args.config),
              'recorded_requests': {'path': str(args.recorded_requests.resolve()),
                                    'sha256': request_hash, 'rows_read': len(rows)},
              'checkpoint': {'path': str(checkpoint),
                             'metadata_hashes': {p.name: digest(p) for p in metadata},
                             'weight_files': [{'name': p.name, 'size': p.stat().st_size,
                                               'mtime_ns': p.stat().st_mtime_ns} for p in weights]},
              'replicas': {str(dp): pack(rows, args.token_totals, dp) for dp in range(2)}}
    receipts = {name: read_json(path) for name, path in
                [('old', args.old_receipt), ('current', args.current_receipt)]}
    for receipt in receipts.values():
        check_files(receipt['isoexec']['path'], receipt['isoexec']['files'])
    if len(receipts['old']['isoexec']['files']) != 721:
        raise ValueError('Old receipt is not the recorded 721-file avoueh snapshot')
    # The only old/current SkyRL change is two worker diagnostic callsites. The
    # directly imported optimizer config helper is exactly unchanged.
    helper = 'skyrl/backends/skyrl_train/distributed/megatron/optimizer.py'
    if receipts['old']['skyrl']['files'][helper] != receipts['current']['skyrl']['files'][helper]:
        raise ValueError('Shared native optimizer-config helper changed')
    check_files(receipts['current']['skyrl']['path'], receipts['current']['skyrl']['files'])
    write_json(out / 'packed-inputs.json', inputs)
    validate_inputs(out / 'packed-inputs.json')
    for variant in ('old-recorded', 'current-off', 'current-on'):
        old = variant == 'old-recorded'
        receipt_path = args.old_receipt if old else args.current_receipt
        receipt = receipts['old' if old else 'current']
        manifest = {'schema': 1, 'variant': variant, 'updates': variant == 'current-on',
                    'receipt': {'path': str(receipt_path.resolve()), 'sha256': digest(receipt_path)},
                    'isoexec': receipt['isoexec'], 'skyrl': receipts['current']['skyrl'],
                    'skyrl_receipt': {'path': str(args.current_receipt.resolve()),
                                      'sha256': digest(args.current_receipt)},
                    'workspace_policy': 'original-late-install' if old else 'early-pinned',
                    'note': 'Direct native harness uses the same unchanged SkyRL optimizer config helper; no worker execution.'}
        write_json(out / f'{variant}.json', manifest)
    print(f'Prepared fixed inputs and three source manifests in {out}')


if __name__ == '__main__':
    main()
