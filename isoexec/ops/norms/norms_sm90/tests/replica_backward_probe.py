"""Two-rank exact norm backward reproduction; outputs/builds must stay external."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from isoexec.ops.norms.norms_sm90 import ops


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--tokens', type=int, default=20480)
    parser.add_argument('--repeats', type=int, default=40)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path('/mnt/local_store').resolve()):
        parser.error('output must be below /mnt/local_store')
    args.out.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ['RANK'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
    records = []
    for family in ['rms', 'gated']:
        for dtype in [torch.bfloat16, torch.float32]:
            name = f'{family}-{str(dtype).split(".")[-1]}'
            torch.manual_seed(21991)
            shape = (args.tokens, 2048) if family == 'rms' else (args.tokens, 8, 128)
            x = torch.randn(shape, device='cuda', dtype=torch.bfloat16).requires_grad_()
            w = torch.randn(shape[-1], device='cuda', dtype=torch.bfloat16).mul_(.05).to(dtype).requires_grad_()
            z = torch.randn_like(x).requires_grad_() if family == 'gated' else None
            dy = torch.randn(shape if family == 'rms' else (args.tokens, 1024), device='cuda', dtype=torch.bfloat16)
            first = None
            row = {'case': name, 'rank': rank, 'tokens': args.tokens, 'repeats': args.repeats,
                   'cross_rank_failures': 0, 'repeat_failures': 0, 'nonfinite': 0, 'backward_ms': []}
            for repeat in range(args.repeats):
                y = ops.rms_norm(x, w, 1e-6, True) if family == 'rms' else ops.gated_rms_norm(x, z, w, 1e-6, True)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                grads = torch.autograd.grad(y, (x, w) if family == 'rms' else (x, w, z), dy)
                end.record()
                dw = grads[1]
                reference = dw.clone()
                dist.broadcast(reference, 0)
                cross = int((dw.contiguous().view(torch.uint8) != reference.contiguous().view(torch.uint8)).sum().item())
                if first is None:
                    first = dw.clone()
                    row['first_hashes'] = {'forward': digest(y), 'dx': digest(grads[0]), 'dw': digest(dw)}
                    if z is not None:
                        row['first_hashes']['dz'] = digest(grads[2])
                    if rank == 0:
                        torch.save({'x': x.detach().cpu(), 'weight': w.detach().cpu(), 'dy': dy.cpu(),
                                    'z': z.detach().cpu() if z is not None else None,
                                    'dw': dw.cpu()}, args.out / f'{name}-operands.pt')
                changed = int((dw.contiguous().view(torch.uint8) != first.contiguous().view(torch.uint8)).sum().item())
                row['cross_rank_failures'] += bool(cross)
                row['repeat_failures'] += bool(changed)
                row['nonfinite'] += int((~torch.isfinite(dw)).sum().item())
                end.synchronize()
                row['backward_ms'].append(start.elapsed_time(end))
                if (cross or changed) and 'first_fault' not in row:
                    row['first_fault'] = {'repeat': repeat, 'different_bytes_cross_rank': cross,
                                          'different_bytes_repeat': changed}
                    torch.save({'actual': dw.cpu(), 'reference': reference.cpu(), 'first': first.cpu(),
                                'case': row['first_fault']}, args.out / f'{name}-rank{rank}-fault.pt')
                del y, grads, reference, dw
            if args.reference_dir:
                old = json.loads((args.reference_dir / f'rank{rank}.json').read_text())
                previous = next(v for v in old if v['case'] == name)
                row['baseline_forward_dx_equal'] = all(row['first_hashes'][k] == previous['first_hashes'][k]
                                                        for k in ['forward', 'dx'] + (['dz'] if z is not None else []))
            records.append(row)
            (args.out / f'rank{rank}.json').write_text(json.dumps(records, indent=2))
            print(json.dumps({k:v for k,v in row.items() if k not in ['backward_ms','first_hashes']}), flush=True)
            del x, w, z, dy, first
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
