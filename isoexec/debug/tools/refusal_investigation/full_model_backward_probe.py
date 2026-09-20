#!/usr/bin/env python3
"""Actual production model/mesh/optimizer with short teacher-forced sequences."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def different_bytes(left, right):
    import torch

    a = left.contiguous().reshape(-1).view(torch.uint8)
    b = right.contiguous().reshape(-1).view(torch.uint8)
    return int((a != b).sum().item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--microbatches', type=int, default=2)
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--token-totals', type=int, nargs='+',
                   help='Exact packed total per microbatch on both DP replicas; overrides --tokens jitter')
    p.add_argument('--no-optimizer-step', action='store_true')
    p.add_argument('--recorded-requests', type=Path)
    p.add_argument('--cpu-snapshots', action='store_true')
    args = p.parse_args()
    if args.microbatches < 1 or args.tokens < 2:
        raise ValueError('Positive microbatch count and at least two tokens required')
    if args.token_totals is not None and (len(args.token_totals) != args.microbatches or min(args.token_totals) < 2):
        raise ValueError('--token-totals must give one total >=2 per microbatch')
    if not args.out.resolve().is_relative_to(Path('/mnt/local_store').resolve()):
        raise ValueError('Generated outputs must remain below /mnt/local_store')
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    # Deliberately import host before installation: actual SkyRL build_module order.
    from isoexec.runtimes.megatron import host
    from isoexec.runtimes.megatron.communicators import prepare_environment, initialize_model_parallel
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.parallel import placement_from_spec
    from isoexec.schema import Axis, PlacementSpec
    from isoexec.runtimes.eager.host import install_trainer_kernels
    from isoexec import api
    from isoexec.models import config_for
    from isoexec.ops.mm import mm_fwd_scope
    from isoexec.runtimes.megatron.optimizer_sync import finish_optimizer_step
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import init_megatron_optim_config
    from omegaconf import OmegaConf
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.packed_seq_params import PackedSeqParams

    rank = int(os.environ['RANK'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.set_num_threads(2)
    prepare_environment()
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    assert dist.get_world_size() == 8
    channels = initialize_model_parallel(tensor_model_parallel_size=4,
        pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=8, expert_tensor_parallel_size=1)
    control = dist.new_group(backend='gloo', timeout=timedelta(minutes=20))
    cpu_tp_groups = [dist.new_group(ranks=list(range(start, start+4)), backend='gloo',
                    timeout=timedelta(minutes=20)) for start in (0,4)]
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_ranks = dist.get_process_group_ranks(tp_group)
    tp_rank, dp_rank = mpu.get_tensor_model_parallel_rank(), mpu.get_data_parallel_rank()
    cpu_tp_group = cpu_tp_groups[dp_rank]
    pgc = host.mpu_process_groups()
    placement = placement_from_spec(PlacementSpec(tp=4, ep=8, dp=2,
        leaves=8, leaf_dtype='bf16', side='trainer', etp=1),
        tp=Axis(4, tp_rank, tp_group),
        ep=Axis(8, mpu.get_expert_model_parallel_rank(), mpu.get_expert_model_parallel_group()),
        dp=Axis(2, dp_rank, mpu.get_data_parallel_group()),
        pp=Axis(1, 0, mpu.get_pipeline_model_parallel_group()),
        etp=Axis(1, 0, None), cp=Axis(1, 0, None), host_groups=pgc)
    topo = HostTopology.from_placement(placement, expt_dp_rank=mpu.get_expert_data_parallel_rank())
    production = json.loads(Path('/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/config.json').read_text())
    policy = production['trainer']['policy']
    model_path = policy['model']['path']
    started = time.monotonic()
    def log(stage, **kw):
        if rank == 0:
            print(json.dumps({'stage': stage, 'seconds': time.monotonic()-started, **kw}), flush=True)
    log('install')
    installs = install_trainer_kernels(model_path)
    model_parallel_cuda_manual_seed(191919)
    cfg = config_for(model_path)
    log('load-model')
    model = api.build(cfg, host='megatron', placement=placement, precision='bf16',
        checkpoint=model_path, device=torch.cuda.current_device(), topo=topo,
        recompute=production['trainer']['gradient_checkpointing'],
        recompute_span=policy['megatron_config']['transformer_config_kwargs']['recompute_num_layers'],
        micro_batch_size=1, pg_collection=pgc)
    log('wrap-ddp-optimizer', model_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
    optimizer_config = init_megatron_optim_config(OmegaConf.create(policy['optimizer_config']),
        policy['megatron_config']['optimizer_config_kwargs'])
    ddp_config = host.default_ddp_config(ep_size=8, **policy['megatron_config']['ddp_config'])
    ddp, optimizer = host.wrap_ddp_and_optimizer(model, ddp_config=ddp_config,
        optimizer_config=optimizer_config, pg_collection=pgc)
    rank_dir = args.out / f'rank{rank}'
    rank_dir.mkdir(exist_ok=True)
    current = {'snapshots': {}, 'calls': {}, 'forward': None, 'native_forward': [],
               'native_exceptions': [], 'ordinal': 0, 'hook_order': []}
    def capture(name, value):
        if args.cpu_snapshots and value.is_cuda:
            saved = torch.empty_like(value, device='cpu', pin_memory=True)
            saved.copy_(value.detach(), non_blocking=True)
            current['snapshots'][name] = saved
        else:
            current['snapshots'][name] = value.detach().clone()
    def watch_grad(name, value):
        if torch.is_grad_enabled() and value.requires_grad:
            value.register_hook(lambda grad: capture(name, grad))
    for name in ['_cublas_mm', '_cublas_bmm', '_cublas_addmm']:
        original = getattr(mm_fwd_scope, name)
        def observed(*a, _name=name, _original=original, **kw):
            if current['forward'] is not None:
                current['native_forward'].append({'operator': _name, 'forward': current['forward'],
                    'shapes': [list(x.shape) for x in a if isinstance(x, torch.Tensor)],
                    'grad_enabled': torch.is_grad_enabled(),
                    'recompute_tls': getattr(mm_fwd_scope._tls, 'recompute', 0),
                    'stack': traceback.format_stack(limit=8)})
            try:
                return _original(*a, **kw)
            except Exception as exc:
                current['native_exceptions'].append({'operator': _name, 'error': repr(exc)})
                raise
        setattr(mm_fwd_scope, name, observed)
    accumulator_refs = []
    replicated = {name: param for name, param in model.named_parameters()
                  if param.requires_grad and getattr(param, 'isoexec_tp_replicated', False)}
    complete = {name: param for name, param in replicated.items()
                if not getattr(param, 'reduce_grad_over_tp', False)}
    router_ids = {id(layer.mlp.router.weight) for layer in model.lm.layers}
    norm_ids = {id(param) for layer in model.lm.layers
                for param in (layer.pre_attn_norm.weight, layer.pre_mlp_norm.weight)}
    norm_ids.add(id(model.lm.final_norm.weight))
    if len(norm_ids) != 81 or len(router_ids) != 40 or not (norm_ids | router_ids) <= {id(p) for p in complete.values()}:
        raise RuntimeError('Production coverage requires all81 seam/final norms and all40 routers as complete TP replicas')
    gradient_prefixes = {}

    def register_parameter_capture(param, prefix):
        gradient_prefixes[id(param)] = prefix
        def incoming(grad):
            capture(f'{prefix}.backward.local_dw', grad)
            capture(f'{prefix}.ddp.before_add', param.main_grad)
            current['hook_order'].append({'ordinal': current['ordinal'], 'boundary': prefix+'.incoming',
                'stream': torch.cuda.current_stream().cuda_stream})
            current['ordinal'] += 1
        def accumulated(*unused):
            capture(f'{prefix}.ddp.after_add', param.main_grad)
            current['hook_order'].append({'ordinal': current['ordinal'], 'boundary': prefix+'.after_add',
                'stream': torch.cuda.current_stream().cuda_stream})
            current['ordinal'] += 1
        param.register_hook(incoming)
        # Same node-hook class as native DDP, inserted after its main_grad.add_ hook.
        grad_acc = param.expand_as(param).grad_fn.next_functions[0][0]
        grad_acc.register_hook(accumulated)
        accumulator_refs.append(grad_acc)

    for layer in model.lm.layers:
        index = layer.index
        prefix = f'layer{index:02d}'
        def pre(_module, a, _i=index, _prefix=prefix):
            number = current['calls'].get(_i, 0) + 1
            current['calls'][_i] = number
            phase = 'original' if number == 1 else 'recompute'
            current['forward'] = {'layer': _i, 'phase': phase}
            capture(f'{_prefix}.{phase}.input', a[0])
            watch_grad(f'{_prefix}.backward.input', a[0])
        def post(_module, a, result, _prefix=prefix):
            current['forward'] = None
        layer.register_forward_pre_hook(pre)
        layer.register_forward_hook(post)
        def trace(name, value, _i=index, _prefix=prefix):
            phase = 'original' if current['calls'][_i] == 1 else 'recompute'
            capture(f'{_prefix}.{phase}.{name}', value)
            watch_grad(f'{_prefix}.backward.{name}', value)
        layer.trace = trace
        score, select = layer.mlp.route_score, layer.mlp.route_select
        def observed_score(x, w, _score=score, _i=index, _prefix=prefix):
            phase = 'original' if current['calls'][_i] == 1 else 'recompute'
            capture(f'{_prefix}.{phase}.router_x', x)
            result = _score(x, w)
            capture(f'{_prefix}.{phase}.router_logits', result)
            watch_grad(f'{_prefix}.backward.dlogits', result)
            return result
        def observed_select(*a, _select=select, _i=index, _prefix=prefix, **kw):
            result = _select(*a, **kw)
            phase = 'original' if current['calls'][_i] == 1 else 'recompute'
            capture(f'{_prefix}.{phase}.router_probs', result.probs)
            watch_grad(f'{_prefix}.backward.full_dprobs', result.probs)
            return result
        layer.mlp.route_score, layer.mlp.route_select = observed_score, observed_select
        register_parameter_capture(layer.mlp.router.weight, prefix)
    for name, param in complete.items():
        if id(param) not in gradient_prefixes:
            register_parameter_capture(param, f'replica.{name}')

    # Native ownership ranges, not full main_grad buffers: after DP reduce-scatter
    # only the optimizer-owned interval is meaningful. This includes TP partials
    # after the existing finalize hook has completed their TP reduction.
    from isoexec.debug.refusal.trainer_update import _owned_parameters
    owned_replicas, known_parameters = _owned_parameters(optimizer)
    if any(param not in known_parameters for param in replicated.values()):
        raise RuntimeError('Replicated parameter missing from native optimizer buffers')
    owned_names = {name: param for name, param in replicated.items() if param in owned_replicas}
    coverage = {'complete_replicated': len(complete), 'norms': len(norm_ids), 'routers': len(router_ids),
                'partial_before_finalize': len(replicated) - len(complete),
                'owned_after_finalize': len(owned_names),
                'owned_partials_after_finalize': sum(getattr(p, 'reduce_grad_over_tp', False) for p in owned_names.values()),
                'gradient_prefixes': {name: gradient_prefixes[id(param)] for name, param in complete.items()}}

    target = model.lm.layers[1].mlp.router.weight
    owner = None
    owned = cpu_param = cpu_optimizer = None
    for opt in getattr(optimizer, 'chained_optimizers', [optimizer]):
        if target in opt.model_param_gbuf_map:
            for model_group, shards in zip(opt.model_fp32_groups, opt.shard_fp32_groups):
                for mp, shard in zip(model_group, shards):
                    if mp is target:
                        owner, owned = opt, shard
    if owner is not None:
        assert owned.numel() == target.numel(), 'Focal router crosses native DP owner shard boundary'
        inner = owner.optimizer
        cpu_param = inner.gpu_params_map_cpu_copy[owned]
        cpu_optimizer = next(o for o in inner.cpu_optimizers if any(
            p is cpu_param for g in o.param_groups for p in g['params']))
        def cpu_state(prefix):
            for name, value in [('param', cpu_param), ('grad', cpu_param.grad),
                                *cpu_optimizer.state[cpu_param].items()]:
                if isinstance(value, torch.Tensor):
                    capture(prefix+'.'+name, value)
        owner.optimizer.register_step_pre_hook(lambda *_: capture('optimizer.gpu_after_clip', owned.decoupled_grad))
        cpu_optimizer.register_step_pre_hook(lambda *_: cpu_state('optimizer.cpu_before'))
        cpu_optimizer.register_step_post_hook(lambda *_: cpu_state('optimizer.cpu_after'))
        owner.optimizer.register_step_post_hook(lambda *_: capture('optimizer.gpu_after_hdo', owned))
    assert (owner is not None) == (dp_rank == 1)
    from megatron.core.tensor_parallel import random as mcore_random
    setup = {'source': __import__('isoexec').__file__, 'checkpoint': model_path,
        'rank': rank, 'tp_rank': tp_rank, 'dp_rank': dp_rank, 'tp_ranks': tp_ranks,
        'recompute': model.recompute, 'recompute_span': model.recompute_span,
        'host_alias_present': hasattr(host, 'mcore_checkpoint'),
        'host_alias_stale': hasattr(host, 'mcore_checkpoint') and host.mcore_checkpoint is not mcore_random.checkpoint,
        'channels': channels, 'installs': installs, 'optimizer_owner': owner is not None,
        'optimizer_config': vars(optimizer_config), 'ddp_config': vars(ddp_config),
        'microbatches': args.microbatches, 'tokens': args.tokens,
        'token_totals': args.token_totals, 'gradient_coverage': coverage}
    (rank_dir/'setup.json').write_text(json.dumps(setup, indent=2, default=str))
    if rank == 0:
        (args.out/'harness.py').write_text(Path(__file__).read_text())

    def compare(stage, batch):
        torch.cuda.synchronize()
        if stage.endswith('before-dp'):
            expected = [f'{prefix}.{boundary}' for prefix in gradient_prefixes.values()
                        for boundary in ['backward.local_dw', 'ddp.before_add', 'ddp.after_add']]
            expected += [f'layer{i:02d}.{boundary}' for i in range(40)
                         for boundary in ['backward.full_dprobs', 'backward.dlogits']]
        elif stage == 'after-dp':
            expected = [f'replica.{name}.after_finalize.owned_gradient' for name in owned_names]
        else:
            expected = []
        if expected:
            missing = [name for name in expected if name not in current['snapshots']]
            misses = [None]*8
            dist.all_gather_object(misses, missing, group=control)
            if any(misses):
                raise RuntimeError(f'Missing full-model gradient coverage: {misses}')
        rows = {}
        nonfinite = {}
        for name, tensor in sorted(current['snapshots'].items()):
            value = tensor.detach().contiguous()
            finite_count = int((~torch.isfinite(value)).sum().item())
            if finite_count:
                nonfinite[name] = finite_count
            reference = value.clone()
            dist.broadcast(reference, src=tp_ranks[0],
                group=tp_group if value.is_cuda else cpu_tp_group)
            count = different_bytes(value, reference)
            if count:
                rows[name] = {'different_bytes': count, 'shape': list(value.shape), 'dtype': str(value.dtype),
                              'max_abs': float((value.float()-reference.float()).abs().max().item())}
        recompute = {}
        for name, value in current['snapshots'].items():
            if '.original.' in name:
                twin = name.replace('.original.', '.recompute.')
                if twin in current['snapshots']:
                    other = current['snapshots'][twin]
                    count = different_bytes(value, other)
                    if count:
                        recompute[name] = {'different_bytes': count, 'max_abs': float((value.float()-other.float()).abs().max().item())}
        note = {'stage': stage, 'tp_differences': rows, 'recompute_differences': recompute,
            'nonfinite': nonfinite,
            'native_forward': current['native_forward'], 'native_exceptions': current['native_exceptions'],
            'calls': current['calls'], 'hook_order': current['hook_order'],
            'gradient_coverage': coverage,
            'captured': len(current['snapshots']), 'seconds': time.monotonic()-started}
        (rank_dir/f'{stage}.json').write_text(json.dumps(note, indent=2))
        flags = [None]*8
        dist.all_gather_object(flags, bool(rows or recompute or nonfinite), group=control)
        if any(flags):
            torch.save({'report': note, 'snapshots': {n:t.cpu() for n,t in current['snapshots'].items()},
                'router_weights': {f'layer{b.index}': b.mlp.router.weight.detach().cpu() for b in model.lm.layers},
                'batch': batch, 'checkpoint': model_path}, rank_dir/f'{stage}-mismatch.pt')
        log(stage, mismatch=any(flags), captured=note['captured'])
        return any(flags)

    ddp.zero_grad_buffer()
    optimizer.zero_grad()
    model.train()
    outcome = 'clean'
    for micro in range(args.microbatches):
        current.update(snapshots={}, calls={}, forward=None, native_forward=[], native_exceptions=[], ordinal=0, hook_order=[])
        tokens = args.token_totals[micro] if args.token_totals is not None else args.tokens + dp_rank*11 + micro*3
        generator = torch.Generator().manual_seed(19819+dp_rank*100+micro)
        lengths = [tokens]
        if args.recorded_requests:
            joined, lengths = [], []
            with args.recorded_requests.open() as stream:
                for index, line in enumerate(stream):
                    if index < micro*2 or index % 2 != dp_rank:
                        continue
                    request = json.loads(line)
                    sequence = request['prompt_token_ids'] + request['output_token_ids']
                    take = min(len(sequence), tokens-len(joined))
                    joined.extend(sequence[:take])
                    lengths.append(take)
                    if len(joined) == tokens:
                        break
            if len(joined) != tokens:
                raise RuntimeError('Insufficient recorded tokens for requested packed batch')
            ids_cpu = torch.tensor([joined], dtype=torch.long)
        else:
            ids_cpu = torch.randint(16, cfg.vocab, (1,tokens), generator=generator)
        ids = ids_cpu.cuda()
        cu_cpu = [0]
        for length in lengths:
            cu_cpu.append(cu_cpu[-1]+length)
        cu = torch.tensor(cu_cpu, device='cuda', dtype=torch.int32)
        psp = PackedSeqParams(qkv_format='thd', cu_seqlens_q=cu, cu_seqlens_kv=cu,
            cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu,
            max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths))
        targets = ids[0].roll(-1)
        loss_mask = torch.ones(tokens, dtype=torch.bool, device='cuda')
        loss_mask[cu[1:].long()-1] = False
        log('forward', micro=micro, tokens=tokens)
        with ddp.no_sync():
            logits = ddp(ids, None, None, packed_seq_params=psp)
            lp = model.unified.compute_logprobs(logits[0], targets, 1.0)
            loss = -lp[loss_mask].mean()/args.microbatches
            log('backward', micro=micro, loss=float(loss.detach()))
            loss.backward()
        if compare(f'micro{micro}-before-dp', {'ids': ids_cpu, 'targets': targets.cpu(), 'cu_seqlens': cu_cpu}):
            outcome = 'mismatch-before-dp'
            break
        del logits, lp, loss
    if outcome == 'clean':
        current.update(snapshots={}, native_forward=[], native_exceptions=[], calls={}, hook_order=[])
        log('native-finalize')
        model.config.finalize_model_grads_func([ddp])
        for name, param in owned_names.items():
            _, _, lo, hi = owned_replicas[param]
            capture(f'replica.{name}.after_finalize.owned_gradient', param.main_grad.reshape(-1)[lo:hi])
        if owner is not None:
            capture('optimizer.gpu_after_dp', target.main_grad)
        if compare('after-dp', {'ids': ids_cpu}):
            outcome = 'mismatch-after-dp'
        elif not args.no_optimizer_step:
            log('native-optimizer-step')
            success, norm, _ = optimizer.step()
            if not success:
                raise RuntimeError('Native optimizer skipped full-model update')
            finish_optimizer_step(optimizer, [ddp])
            capture('optimizer.model_after_finish', target)
            for block in model.lm.layers:
                capture(f'optimizer.layer{block.index:02d}.weight_after_finish', block.mlp.router.weight)
            if compare('after-optimizer', {'ids': ids_cpu}):
                outcome = 'mismatch-after-optimizer'
            log('optimizer-finished', grad_norm=float(norm))
    summary = {'rank': rank, 'outcome': outcome, 'seconds': time.monotonic()-started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated()}
    (rank_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    dist.barrier()
    log('DONE', outcome=outcome)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
