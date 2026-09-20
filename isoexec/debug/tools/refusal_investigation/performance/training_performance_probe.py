#!/usr/bin/env python3
"""Hook-free native training/update timing; teacher-forced NLL, not full PPO."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

from performance_common import (
    digest,
    external,
    positive,
    validate_config,
    validate_import_origins,
    validate_inputs,
    validate_manifest,
    write_json,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant-manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input-bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--warmup-updates', type=positive, default=3)
    parser.add_argument('--measured-updates', type=positive, default=5)
    parser.add_argument('--cpu-threads', type=positive, default=24)
    parser.add_argument('--validate-only', action='store_true')
    return parser.parse_args()


def main():
    args = arguments()
    manifest = validate_manifest(args.variant_manifest)
    inputs = validate_inputs(args.input_bundle)
    production = validate_config(args.config, inputs)
    out = external(args.out)
    if args.cpu_threads != 24:
        raise ValueError('This matched-production experiment requires 24 CPU threads')
    if args.validate_only:
        print(f'CPU validation passed: {manifest["variant"]}; packed totals {inputs["token_totals"]}')
        return
    if os.environ.get('PERFORMANCE_GPU_EXECUTION') != 'explicit-launcher-request':
        raise ValueError('Use the reviewed launcher with --execute after GPU release')

    # No torch, Megatron, SkyRL or IsoExec import occurs above the validation exit.
    # Preserve the measured native host/checkpoint import order.
    # isort: off
    import numpy as np
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    # Match actual SkyRL build_module ordering. Late/cached binding is a variant.
    from isoexec.runtimes.megatron import host
    from isoexec.runtimes.megatron.communicators import prepare_environment, initialize_model_parallel
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.parallel import placement_from_spec
    from isoexec.schema import Axis, PlacementSpec
    from isoexec.runtimes.eager.host import install_trainer_kernels
    from isoexec import api
    from isoexec.models import config_for
    from isoexec.runtimes.megatron.optimizer_sync import finish_optimizer_step
    from isoexec.debug.refusal.weights import record_trainer_sync
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import (
        init_megatron_optim_config, get_megatron_optimizer_param_scheduler,
    )
    from omegaconf import OmegaConf
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.packed_seq_params import PackedSeqParams
    # isort: on

    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(args.cpu_threads)
    random.seed(inputs['seed'])
    np.random.seed(inputs['seed'])
    torch.manual_seed(inputs['seed'])
    prepare_environment()
    dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    if dist.get_world_size() != 8:
        raise ValueError('Requires exactly eight ranks')
    channels = initialize_model_parallel(tensor_model_parallel_size=4,
        pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=8, expert_tensor_parallel_size=1)
    control = dist.new_group(backend='gloo', timeout=timedelta(minutes=30))
    tp_rank, dp_rank = mpu.get_tensor_model_parallel_rank(), mpu.get_data_parallel_rank()
    pgc = host.mpu_process_groups()
    placement = placement_from_spec(PlacementSpec(tp=4, ep=8, dp=2,
        leaves=8, leaf_dtype='bf16', side='trainer', etp=1),
        tp=Axis(4, tp_rank, mpu.get_tensor_model_parallel_group()),
        ep=Axis(8, mpu.get_expert_model_parallel_rank(), mpu.get_expert_model_parallel_group()),
        dp=Axis(2, dp_rank, mpu.get_data_parallel_group()),
        pp=Axis(1, 0, mpu.get_pipeline_model_parallel_group()),
        etp=Axis(1, 0, None), cp=Axis(1, 0, None), host_groups=pgc)
    topo = HostTopology.from_placement(placement, expt_dp_rank=mpu.get_expert_data_parallel_rank())
    policy = production['trainer']['policy']
    model_path = inputs['checkpoint']['path']
    install_trainer_kernels(model_path)
    model_parallel_cuda_manual_seed(inputs['seed'])
    model = api.build(config_for(model_path), host='megatron', placement=placement,
        precision='bf16', checkpoint=model_path, device=torch.cuda.current_device(),
        topo=topo, recompute=production['trainer']['gradient_checkpointing'],
        recompute_span=policy['megatron_config']['transformer_config_kwargs']['recompute_num_layers'],
        micro_batch_size=1, pg_collection=pgc)
    optimizer_config = init_megatron_optim_config(OmegaConf.create(policy['optimizer_config']),
        policy['megatron_config']['optimizer_config_kwargs'])
    ddp_config = host.default_ddp_config(ep_size=8, **policy['megatron_config']['ddp_config'])
    ddp, optimizer = host.wrap_ddp_and_optimizer(model, ddp_config=ddp_config,
        optimizer_config=optimizer_config, pg_collection=pgc)
    updates_per_step = (production['trainer']['train_batch_size']
                        // production['trainer']['policy_mini_batch_size']
                        * production['trainer']['update_epochs_per_batch'])
    scheduler = get_megatron_optimizer_param_scheduler(
        optimizer, OmegaConf.create(policy['optimizer_config']),
        num_training_steps=production['trainer']['max_training_steps'] * updates_per_step)
    expandable = bool(production['trainer']['use_expandable_segments'])
    if expandable:
        torch._C._accelerator_setAllocatorSettings('expandable_segments:True')
    empty_cuda_cache = bool(policy['megatron_config']['empty_cuda_cache'])
    check_update = None
    if manifest['updates']:
        from isoexec.debug.refusal.trainer_update import check_update
    rank_dir = out / f'rank{rank}'
    rank_dir.mkdir(parents=True, exist_ok=False)
    # Common untimed initial resident receipt supplies the real diagnostic identity.
    # No synthetic state/optimizer mappings or hashing hooks are installed.
    record_trainer_sync(model, 'performance:0', run_name='timing')
    batches = []
    for batch in inputs['replicas'][str(dp_rank)]:
        ids = torch.tensor([batch['token_ids']], dtype=torch.long, device='cuda')
        cu = torch.tensor(batch['cu_seqlens'], dtype=torch.int32, device='cuda')
        packed = PackedSeqParams(qkv_format='thd', cu_seqlens_q=cu, cu_seqlens_kv=cu,
            cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu,
            max_seqlen_q=batch['max_seqlen'], max_seqlen_kv=batch['max_seqlen'])
        targets = ids[0].roll(-1)
        mask = torch.ones(ids.numel(), dtype=torch.bool, device='cuda')
        mask[torch.tensor(batch['masked_positions'], device='cuda', dtype=torch.long)] = False
        batches.append((ids, packed, targets, mask, batch['valid_tokens']))
    setup = {'variant': manifest['variant'], 'rank': rank, 'tp_rank': tp_rank, 'dp_rank': dp_rank,
        'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
        'interop_threads': torch.get_num_interop_threads(), 'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'source': str(Path(host.__file__).resolve()), 'source_receipt_head': manifest['isoexec']['head'],
        'input_sha256': digest(args.input_bundle), 'config_sha256': digest(args.config),
        'manifest_sha256': digest(args.variant_manifest), 'seed': inputs['seed'],
        'harness_sha256': digest(Path(__file__)),
        'runtime_files_sha256': hashlib.sha256(json.dumps(manifest['isoexec']['files'], sort_keys=True).encode()).hexdigest(),
        'placement': {'tp': 4, 'dp': 2, 'ep': 8, 'etp': 1}, 'channels': channels,
        'workspace_bytes': [torch.backends.cuda.cublas_workspace_size(),
                            torch.backends.cuda.cublaslt_workspace_size()],
        'checkpoint_alias_present': hasattr(host, 'mcore_checkpoint'),
        'microbatches_per_update': len(batches), 'token_totals': inputs['token_totals'],
        'valid_tokens': [b['valid_tokens'] for b in inputs['replicas'][str(dp_rank)]],
        'loss': 'teacher-forced-nll', 'diagnostics': manifest['updates'],
        'warmup_updates': args.warmup_updates, 'measured_updates': args.measured_updates,
        'optimizer_config': policy['optimizer_config'],
        'optimizer_config_kwargs': policy['megatron_config']['optimizer_config_kwargs'],
        'ddp_config': policy['megatron_config']['ddp_config'],
        'scheduler_horizon': production['trainer']['max_training_steps'] * updates_per_step,
        'gpu_name': torch.cuda.get_device_name(), 'capture_hooks_installed': False,
        'expandable_segments_after_init': expandable,
        'empty_cuda_cache_before_finalize': empty_cuda_cache}
    setup['import_origins'] = validate_import_origins(manifest, sys.modules)
    write_json(rank_dir / 'setup.json', setup)
    global_valid_tokens = sum(b['valid_tokens'] for batches_dp in inputs['replicas'].values() for b in batches_dp)
    model.train()
    ddp.zero_grad_buffer()
    optimizer.zero_grad()
    results = []
    census_start = None
    for update in range(args.warmup_updates + args.measured_updates):
        if update == args.warmup_updates:
            from isoexec.ops.mm.mm_cublaslt import cublaslt_census
            census_start = cublaslt_census()
            write_json(rank_dir / 'warmed-import-origins.json', validate_import_origins(manifest, sys.modules))
        dist.barrier(group=control)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        losses = []
        for ids, packed, targets, mask, valid_tokens in batches:
            with ddp.no_sync():
                logits = ddp(ids, None, None, packed_seq_params=packed)
                logprobs = model.unified.compute_logprobs(logits[0], targets, 1.0)
                # Fixed-shape reduction avoids CUDA boolean-index nonzero/host sync.
                loss = -(logprobs * mask).sum() / valid_tokens / len(batches)
                losses.append(loss.detach())
                loss.backward()
            del logits, logprobs, loss
        if update == 0:
            memory = {'phase': 'post-backward-before-diagnostic-sync',
                      'allocated_before': torch.cuda.memory_allocated(),
                      'reserved_before': torch.cuda.memory_reserved(),
                      'peak_allocated': torch.cuda.max_memory_allocated(),
                      'peak_reserved': torch.cuda.max_memory_reserved()}
            write_json(rank_dir / 'first-warmup-memory.json', memory)
            # Diagnostic first warmup only: surface earlier asynchronous errors
            # before attributing a later NCCL allocation failure to memory pressure.
            torch.cuda.synchronize()
            memory['post_backward_sync_succeeded'] = True
            memory['driver_free_before'], memory['driver_total'] = torch.cuda.mem_get_info()
            write_json(rank_dir / 'first-warmup-memory.json', memory)
        # Match the worker's complete forward_backward call boundary, not each micro.
        if empty_cuda_cache:
            torch.cuda.empty_cache()
        if update == 0:
            memory.update(phase='cache-released-before-finalize',
                          allocated_after=torch.cuda.memory_allocated(),
                          reserved_after=torch.cuda.memory_reserved(),
                          driver_free_after=torch.cuda.mem_get_info()[0])
            write_json(rank_dir / 'first-warmup-memory.json', memory)
        if check_update is not None:
            check_update(model, optimizer, 'before-finalize')
        model.config.finalize_model_grads_func([ddp])
        if check_update is not None:
            check_update(model, optimizer, 'after-finalize')
        success, grad_norm, _ = optimizer.step()
        scheduler.step(1)
        optimizer.zero_grad()
        finish_optimizer_step(optimizer, [ddp])
        if check_update is not None:
            check_update(model, optimizer, 'after-step')
        ddp.zero_grad_buffer()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        # Scalar transfers, validation, reporting and cross-rank collection are untimed.
        loss_value = float(torch.stack(losses).sum().item())
        norm_value = float(grad_norm)
        row = {'rank': rank, 'update': update + 1, 'warmup': update < args.warmup_updates,
               'seconds': elapsed, 'loss': loss_value, 'grad_norm': norm_value,
               'success': bool(success), 'next_lr': float(optimizer.param_groups[0]['lr']), 'peak_gpu_bytes': torch.cuda.max_memory_allocated()}
        peers = [None] * dist.get_world_size()
        dist.all_gather_object(peers, row, group=control)
        if any(not r['success'] or not math.isfinite(r['loss']) or not math.isfinite(r['grad_norm']) for r in peers):
            write_json(rank_dir / 'invalid-update.json', peers)
            raise RuntimeError('Nonfinite or skipped native update; timing is invalid')
        results.append(row)
        write_json(rank_dir / 'updates.json', results)
        if rank == 0:
            critical = max(r['seconds'] for r in peers)
            print(json.dumps({'update': update + 1, 'warmup': row['warmup'],
                'max_rank_seconds': critical, 'global_valid_tokens': global_valid_tokens,
                'valid_tokens_per_second': global_valid_tokens / critical,
                'rank_seconds': [r['seconds'] for r in peers]}), flush=True)
            write_json(out / f'update{update + 1}.json', peers)
    from isoexec.ops.mm.mm_cublaslt import cublaslt_census
    write_json(rank_dir / 'provider-census.json', {'before_measured': census_start,
               'after_measured': cublaslt_census(),
               'scope': 'Existing forward served/declined counters only; no native algorithm or exception attribution.'})
    write_json(rank_dir / 'final-import-origins.json', validate_import_origins(manifest, sys.modules))
    measured = [r for r in results if not r['warmup']]
    write_json(rank_dir / 'summary.json', {'status': 'completed', 'setup': setup, 'measured': measured})
    dist.barrier(group=control)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
