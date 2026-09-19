#!/usr/bin/env python3
"""One production MoE module, actual TP4/DP2/EP8 backward; no optimizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tokens', default='17,127,511,1024,2048,4096,8192')
    parser.add_argument('--microbatches', type=int, default=4)
    parser.add_argument('--inject-case', type=int, default=-1)
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path('/mnt/local_store').resolve()):
        raise ValueError('Generated outputs must remain below /mnt/local_store')
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    from isoexec.runtimes.megatron.communicators import prepare_environment, initialize_model_parallel
    from isoexec.runtimes.megatron.host import mpu_process_groups
    from isoexec.runtimes.megatron import host as megatron_host
    from isoexec.runtimes.parallel import placement_from_spec, shard_meta
    from isoexec.schema import Axis, PlacementSpec, SequenceContext
    from isoexec.runtimes.eager.host import install_trainer_kernels
    from isoexec.runtimes.sharded import sharded_trainer_op_table
    from isoexec.models import config_for
    from isoexec.common.stack import build_unified_model
    from isoexec.ops.mm import mm_fwd_scope

    rank = int(os.environ['RANK'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.set_num_threads(2)
    prepare_environment()
    dist.init_process_group('nccl')
    assert dist.get_world_size() == 8
    plan = initialize_model_parallel(tensor_model_parallel_size=4,
        pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=8, expert_tensor_parallel_size=1)
    control = dist.new_group(backend='gloo')
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_ranks = dist.get_process_group_ranks(tp_group)
    tp_rank, dp_rank = mpu.get_tensor_model_parallel_rank(), mpu.get_data_parallel_rank()
    placement = placement_from_spec(PlacementSpec(tp=4, ep=8, dp=2,
        leaves=8, leaf_dtype='bf16', side='trainer', etp=1),
        tp=Axis(4, tp_rank, tp_group),
        ep=Axis(8, mpu.get_expert_model_parallel_rank(), mpu.get_expert_model_parallel_group()),
        dp=Axis(2, dp_rank, mpu.get_data_parallel_group()),
        pp=Axis(1, 0, mpu.get_pipeline_model_parallel_group()),
        etp=Axis(1, 0, None), cp=Axis(1, 0, None), host_groups=mpu_process_groups())
    model_path = '/mnt/local_storage/isoexec-bringup/models/Qwen3.5-35B-A3B-Base'
    installs = install_trainer_kernels(model_path)
    if args.recompute:
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        model_parallel_cuda_manual_seed(191919)
    cfg = config_for(model_path)
    full = shard_meta(build_unified_model(cfg, sharded_trainer_op_table(cfg)), placement)
    layer = full.lm.layers[1].mlp
    specs = {name: full.shard_plan['lm.layers.1.mlp.' + name]
             for name, _ in layer.named_parameters()}
    layer.to_empty(device='cuda')
    # Exactly the storage mode after native Megatron release_to_storage_owner:
    # no expert alias hook; production MoE constructs differentiable packed stacks.
    assert layer.expert_views is None
    with torch.no_grad():
        for name, param in layer.named_parameters():
            spec = specs[name]
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
            generator = torch.Generator(device='cuda').manual_seed(seed)
            full_weight = torch.randn(spec.full_shape, generator=generator,
                                      device='cuda', dtype=torch.float32) * 0.02
            param.copy_(spec.slice(full_weight))
    del full_weight, full
    assert list(layer.router.weight.shape) == [256, 2048]
    assert len(layer.held_experts()) == 32
    rank_dir = args.out / f'rank{rank}'
    rank_dir.mkdir(exist_ok=True)
    setup = {'rank': rank, 'tp_rank': tp_rank, 'dp_rank': dp_rank, 'tp_ranks': tp_ranks,
             'ep_ranks': dist.get_process_group_ranks(mpu.get_expert_model_parallel_group()),
             'spec': vars(layer.spec), 'channel_plan': plan, 'bindings': layer.describe(),
             'installs': installs, 'source': __import__('isoexec').__file__,
             'shapes': {n: list(p.shape) for n, p in layer.named_parameters()},
             'expert_storage': 'stack, as after Megatron release_to_storage_owner',
             'recompute': args.recompute}
    from megatron.core.tensor_parallel import random as mcore_random
    setup['host_checkpoint_matches_patched_module'] = (
        not hasattr(megatron_host, 'mcore_checkpoint')
        or megatron_host.mcore_checkpoint is mcore_random.checkpoint)
    (rank_dir / 'setup.json').write_text(json.dumps(setup, indent=2, default=str))
    current = {'case': -1, 'snapshots': {}, 'native_mm': 0, 'native_exceptions': []}
    native_mm = mm_fwd_scope._cublas_mm
    def observed_mm(a, b):
        current['native_mm'] += 1
        if current.get('in_forward', False):
            current['native_mm_in_forward'].append({'a': list(a.shape), 'b': list(b.shape),
                'graph_task': mm_fwd_scope._in_autograd_graph_task(),
                'recompute_tls': getattr(mm_fwd_scope._tls, 'recompute', 0),
                'grad_enabled': torch.is_grad_enabled()})
        try:
            return native_mm(a, b)
        except Exception as exc:
            current['native_exceptions'].append(repr(exc))
            # Preserve production fallback behavior but never hide that it occurred.
            raise
    mm_fwd_scope._cublas_mm = observed_mm
    native_bmm = mm_fwd_scope._cublas_bmm
    def observed_bmm(a, b):
        current['native_bmm'] += 1
        if current.get('in_forward', False):
            current['native_bmm_in_forward'].append({'a': list(a.shape), 'b': list(b.shape),
                'graph_task': mm_fwd_scope._in_autograd_graph_task(),
                'recompute_tls': getattr(mm_fwd_scope._tls, 'recompute', 0),
                'grad_enabled': torch.is_grad_enabled()})
        try:
            return native_bmm(a, b)
        except Exception as exc:
            current['native_exceptions'].append('bmm: ' + repr(exc))
            raise
    mm_fwd_scope._cublas_bmm = observed_bmm

    def capture(name, tensor):
        current['snapshots'][name] = tensor.detach().clone()
    original_score, original_select = layer.route_score, layer.route_select
    def score(x, w):
        current['forward_calls'] += 1
        capture('x', x)
        result = original_score(x, w)
        if current['forward_calls'] == 1:
            capture('initial_logits', result)
        capture('logits', result)
        def dlogits(gradient):
            if rank == 2 and current['case'] == args.inject_case:
                gradient = gradient.clone()
                index = int(gradient.abs().reshape(-1).argmax().item())
                gradient.view(torch.int32).reshape(-1)[index].bitwise_xor_(1 << 20)
                current['injection_index'] = index
            capture('dlogits', gradient)
            return gradient
        if result.requires_grad:
            result.register_hook(dlogits)
        return result
    def select(*a, **kw):
        result = original_select(*a, **kw)
        capture('indices', result.indices)
        capture('probs', result.probs)
        if result.probs.requires_grad:
            result.probs.register_hook(lambda gradient: capture('full_dprobs', gradient))
        return result
    layer.route_score, layer.route_select = score, select
    layer.router.weight.register_hook(lambda gradient: capture('local_dw', gradient))
    order = ['x', 'logits', 'indices', 'probs', 'output', 'full_dprobs', 'dlogits',
             'local_dw', 'accumulated_dw', 'dx']
    started = time.monotonic()
    case_id = 0
    records = []
    outcome = 'clean'
    for update, base_tokens in enumerate(map(int, args.tokens.split(','))):
        layer.zero_grad(set_to_none=True)
        for micro in range(args.microbatches):
            tokens = base_tokens + (micro % 3) * 3 + dp_rank * 11
            current.update(case=case_id, snapshots={}, native_mm=0, native_exceptions=[], forward_calls=0,
                           in_forward=False, native_mm_in_forward=[], native_bmm=0, native_bmm_in_forward=[])
            generator = torch.Generator(device='cuda').manual_seed(271919 + case_id + dp_rank * 10000)
            x = torch.randn((tokens, 2048), device='cuda', dtype=torch.bfloat16,
                            generator=generator).requires_grad_()
            dy = torch.randn((tokens, 2048), device='cuda', dtype=torch.bfloat16,
                             generator=generator) * (2.0 ** -10)
            seq = SequenceContext(torch.arange(tokens, device='cuda'),
                torch.tensor([0, tokens], device='cuda', dtype=torch.int32), tokens)
            def run_layer(h):
                current['in_forward'] = True
                try:
                    result = layer(h, seq, {})
                    capture('initial_output' if current['forward_calls'] == 1 else 'recompute_output', result)
                    return result
                finally:
                    current['in_forward'] = False
            if args.recompute:
                # Baseline used a captured alias; the corrected host resolves the defining module.
                checkpoint = (megatron_host.mcore_checkpoint if hasattr(megatron_host, 'mcore_checkpoint')
                              else megatron_host.random.checkpoint)
                y = checkpoint(run_layer, False, x)
            else:
                y = run_layer(x)
            capture('output', y)
            y.backward(dy)
            capture('dx', x.grad)
            capture('accumulated_dw', layer.router.weight.grad)
            missing = sorted(set(order) - current['snapshots'].keys())
            all_missing = [None] * 8
            dist.all_gather_object(all_missing, missing, group=control)
            if any(all_missing):
                raise RuntimeError(f'Incomplete gradient boundary coverage: {all_missing}')
            comparisons = {}
            for boundary in order:
                value = current['snapshots'][boundary].contiguous()
                reference = value.clone()
                dist.broadcast(reference, src=tp_ranks[0], group=tp_group)
                integer = {torch.bfloat16: torch.int16, torch.float32: torch.int32,
                           torch.int32: torch.int32}[value.dtype]
                neq = value.view(integer) != reference.view(integer)
                count = int(neq.sum().item())
                comparisons[boundary] = {'mismatched_elements': count,
                    'elements': value.numel(), 'dtype': str(value.dtype),
                    'nonfinite': int((~torch.isfinite(value)).sum().item())}
                if count:
                    where = neq.nonzero()[0].tolist()
                    comparisons[boundary].update(first_index=where,
                        max_abs=float((value.float()-reference.float()).abs().max().item()))
            record = {'case': case_id, 'update': update, 'micro': micro, 'tokens': tokens,
                      'comparisons': comparisons, 'native_mm': current['native_mm'],
                      'native_exceptions': current['native_exceptions'],
                      'native_mm_in_forward': current['native_mm_in_forward'],
                      'native_bmm': current['native_bmm'],
                      'native_bmm_in_forward': current['native_bmm_in_forward'],
                      'forward_calls': current['forward_calls'],
                      'recompute_logits_equal': torch.equal(
                          current['snapshots']['initial_logits'].view(torch.int32),
                          current['snapshots']['logits'].view(torch.int32)),
                      'recompute_output_equal': (not args.recompute or torch.equal(
                          current['snapshots']['initial_output'].view(torch.int16),
                          current['snapshots']['recompute_output'].view(torch.int16))),
                      'seconds': time.monotonic()-started}
            flags = [None] * 8
            flag = (any(x['mismatched_elements'] or x['nonfinite'] for x in comparisons.values())
                    or not record['recompute_logits_equal']
                    or not record['recompute_output_equal']
                    or current['forward_calls'] != (2 if args.recompute else 1))
            dist.all_gather_object(flags, flag, group=control)
            records.append(record)
            (rank_dir / 'records.json').write_text(json.dumps(records, indent=2))
            if rank == 0:
                print(json.dumps({'case': case_id, 'base_tokens': base_tokens,
                                  'any_mismatch': any(flags), 'seconds': record['seconds']}), flush=True)
            if any(flags):
                # Every rank preserves its own exact boundary tensors and parameters,
                # including the clean reference rank needed to reproduce the difference.
                torch.save({'case': record, 'boundaries': {n: t.cpu() for n,t in current['snapshots'].items()},
                            'parameters': {n: p.detach().cpu() for n,p in layer.named_parameters()},
                            'dy': dy.cpu()}, rank_dir / 'first-mismatch.pt')
                outcome = 'mismatch'
                break
            del y, x, dy, seq, value, reference, neq
            case_id += 1
        if outcome != 'clean':
            break
    summary = {'rank': rank, 'outcome': outcome, 'cases': len(records),
               'seconds': time.monotonic()-started,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'injection_case': args.inject_case}
    (rank_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    dist.barrier()
    if rank == 0:
        print('DONE', json.dumps(summary), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
