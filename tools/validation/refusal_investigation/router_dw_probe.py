"""Bounded real FWD_ONLY backward mm probe; no model or optimizer changes."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
os.environ['CUBLASLT_WORKSPACE_SIZE'] = '1'
import torch
import torch.distributed as dist
from isoexec.ops.mm import batch_invariant_install, mm_fwd_scope

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--token-range', '--tokenrange', type=int, nargs=2,
                    metavar=('FIRST', 'LAST'), help='Inclusive token-count sweep')
parser.add_argument('--repeats', type=int, default=20)
parser.add_argument('--layouts', nargs='+', choices=['production', 'offset-alignment', 'padded-leading-dim'],
                    default=['production', 'offset-alignment', 'padded-leading-dim'])
parser.add_argument('--progress-interval', type=int, default=1)
parser.add_argument('--inject-rank', type=int, help='Negative control: flip one output bit on this rank')
parser.add_argument('--inject-token-count', type=int, default=128)
args = parser.parse_args()
if args.repeats < 1 or args.progress_interval < 1:
    parser.error('repeats and progress-interval must be positive')
if args.token_range and not 1 <= args.token_range[0] <= args.token_range[1]:
    parser.error('token-range must satisfy 1 <= FIRST <= LAST')
token_counts = (range(args.token_range[0], args.token_range[1] + 1) if args.token_range else
                [1, 17, 128, 511, 1024, 2048, 4096, 8192, 10240, 16384])
if args.inject_rank is not None and args.inject_token_count not in token_counts:
    parser.error('inject-token-count must be present in the sweep')
root = args.out.resolve()
if not root.is_relative_to(Path('/mnt/local_store').resolve()):
    raise ValueError('Output must be below /mnt/local_store')
root.mkdir(parents=True, exist_ok=True)
rank = int(os.environ['RANK'])
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl', device_id=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
if args.inject_rank is not None and not 0 <= args.inject_rank < dist.get_world_size():
    raise ValueError('inject-rank is outside the process group')
batch_invariant_install.install()
torch.set_num_threads(1)
mm, _ = mm_fwd_scope.make_scoped_impls()
calls = []
native = mm_fwd_scope._cublas_mm
def observed_native(a, b):
    calls.append((a.shape, a.stride(), b.shape, b.stride(), a.data_ptr(), b.data_ptr()))
    try:
        return native(a, b)
    except Exception as exc:
        (root / f'native-exception-r{rank}.json').write_text(json.dumps({'error': repr(exc)}))
        raise SystemExit('native backward failed; silent fallback disabled in this probe') from exc
mm_fwd_scope._cublas_mm = observed_native

class DW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, a, b):
        ctx.save_for_backward(a, b)
        return torch.zeros((), device=w.device)
    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        assert not mm_fwd_scope.use_batch_invariant()
        return mm(a, b), None, None

def compute(a, b):
    w = torch.empty((256, 2048), device='cuda', requires_grad=True)
    return torch.autograd.grad(DW.apply(w, a, b), w)[0]

summary = {'rank': rank, 'torch': torch.__version__, 'git': torch.version.git_version,
           'blas': str(torch.backends.cuda.preferred_blas_library()),
           'tf32': torch.backends.cuda.matmul.allow_tf32,
           'precision': torch.get_float32_matmul_precision(),
           'arguments': vars(args) | {'out': str(root)}, 'cases': []}
start = time.monotonic()
total = 0
bad = 0
injected = False
case_log = (root / f'rank{rank}-cases.jsonl').open('w', buffering=1)
for tokens in token_counts:
    torch.manual_seed(81919 + tokens)
    x = torch.randn(tokens, 2048, device='cuda', dtype=torch.bfloat16).float()
    dy = torch.randn(tokens, 256, device='cuda', dtype=torch.float32)
    mask = (torch.arange(256, device='cuda')[None, :] - torch.arange(tokens, device='cuda')[:, None]) % 32 == 0
    dy = dy * mask
    for layout in args.layouts:
        if layout == 'production':
            b, a = x, dy.t()
        elif layout == 'offset-alignment':
            # Deliberately vary rank alignment; this is a diagnostic extension, not claimed production layout.
            offset = [0, 1, 2, 4, 8, 16, 32, 64][rank]
            bs = torch.empty(x.numel() + offset, device='cuda')
            b = bs[offset:].view_as(x)
            b.copy_(x)
            ads = torch.empty(dy.numel() + offset, device='cuda')
            av = ads[offset:].view_as(dy)
            av.copy_(dy)
            a = av.t()
        else:
            # Same values with rank-dependent leading dimensions, also diagnostic extension.
            bs = torch.empty((tokens, 2048 + rank), device='cuda')
            b = bs[:, :2048]
            b.copy_(x)
            ads = torch.empty((tokens, 256 + rank), device='cuda')
            av = ads[:, :256]
            av.copy_(dy)
            a = av.t()
        first = None
        case = {'tokens': tokens, 'layout': layout, 'a_stride': list(a.stride()),
                'b_stride': list(b.stride()), 'a_mod256': a.data_ptr() % 256,
                'b_mod256': b.data_ptr() % 256, 'cross_rank_bad': 0, 'repeat_bad': 0,
                'nonfinite': 0}
        for repeat in range(args.repeats):
            # Different live allocations change output addresses while leaving operands fixed.
            trash = [torch.empty((256, 2048), device='cuda') for _ in range((rank + repeat) % 5)]
            out = compute(a, b)
            if first is None:
                first = out.clone()
            if rank == args.inject_rank and tokens == args.inject_token_count and not injected:
                index = int(out.abs().argmax().item())
                out.view(torch.int32).reshape(-1)[index] ^= 1
                case['injected'] = {'repeat': repeat, 'index': index, 'xor': 1}
                injected = True
            reference = out.clone()
            dist.broadcast(reference, src=0)
            cross_bad = int((out.view(torch.int32) != reference.view(torch.int32)).sum().item())
            repeat_bad = int((out.view(torch.int32) != first.view(torch.int32)).sum().item())
            nonfinite = int((~torch.isfinite(out)).sum().item())
            total += 1
            case['cross_rank_bad'] += bool(cross_bad)
            case['repeat_bad'] += bool(repeat_bad)
            case['nonfinite'] += nonfinite
            if (cross_bad or repeat_bad or nonfinite) and case.get('first_fault') is None:
                delta = (out - reference).abs()
                case['first_fault'] = {'repeat': repeat, 'different_elements': cross_bad,
                                       'repeat_different_elements': repeat_bad,
                                       'nonfinite': nonfinite,
                                       'max_absolute_delta': float(delta.max().item()),
                                       'output_ptr_mod256': out.data_ptr() % 256}
                torch.save({'a': a.cpu(), 'b': b.cpu(), 'out': out.cpu(), 'reference': reference.cpu(),
                            'first': first.cpu(), 'case': case}, root / f'fault-r{rank}-m{tokens}-{layout}.pt')
            bad += bool(cross_bad or repeat_bad or nonfinite)
            del trash, out, reference
        case['sha256'] = hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest()
        summary['cases'].append(case)
        case_log.write(json.dumps(case) + '\n')
        if rank == 0 and (len(summary['cases']) % args.progress_interval == 0 or case.get('first_fault')):
            print(json.dumps(case), flush=True)
        del a, b, first
    del x, dy, mask
case_log.close()

# Profile one representative native backward to identify its selected kernel without changing selection.
torch.manual_seed(999)
a = torch.randn(8192, 256, device='cuda').t()
b = torch.randn(8192, 2048, device='cuda', dtype=torch.bfloat16).float()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    compute(a, b)
    torch.cuda.synchronize()
prof.export_chrome_trace(str(root / f'profile-r{rank}.json'))
summary.update(total=total, bad=bad, injected=injected, native_calls=len(calls), seconds=time.monotonic()-start)
(root / f'rank{rank}.json').write_text(json.dumps(summary, indent=2))
dist.barrier()
if rank == 0:
    print('DONE', json.dumps({'total_per_rank': total, 'seconds': summary['seconds']}), flush=True)
dist.destroy_process_group()
