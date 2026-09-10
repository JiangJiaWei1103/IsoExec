"""Real GLM TP/ETP trainer score comparison and full decoder backward, no optimizer.

Launch with torchrun --nproc-per-node=2 under an exclusive two-GPU lease.
"""
import argparse
import json
import os
from datetime import timedelta
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--engine-receipt', required=True)
    parser.add_argument('--tp1-receipt', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--forward-only', action='store_true')
    args = parser.parse_args()
    engine = json.loads(Path(args.engine_receipt).read_text())
    tp1 = json.loads(Path(args.tp1_receipt).read_text())
    assert tp1['trainer_engine_exact']
    for actual, expected in zip(engine['rows'], tp1['rows'], strict=True):
        assert all(actual[key] == expected[key] for key in ('prompt', 'generated', 'logprobs'))
    from isoexec.runtimes.eager.host import apply_trainer_env, install_trainer_kernels
    apply_trainer_env(args.model)
    import torch
    import torch.distributed as dist
    from isoexec import api
    from isoexec.ops.collectives.nccl_channels import declare_and_options
    from isoexec.ops.collectives.pik_tp_invariant import _disable_pik_p2p
    from isoexec.runtimes.parallel import sum_over_tp_grads
    from isoexec.schema import Axis, Placement, SequenceContext

    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    local = int(os.environ['LOCAL_RANK'])
    if world not in (2, 4, 8):
        raise ValueError('this gate requires TP/ETP 2, 4, or 8')
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=120),
                            pg_options=declare_and_options(tp=world))
    try:
        install_trainer_kernels(args.model)
        _disable_pik_p2p()
        axis, one = Axis(world, rank, dist.group.WORLD), Axis(1, 0, None)
        placement = Placement(tp=axis, etp=axis, ep=one, dp=one, pp=one, cp=one,
                              side='trainer', leaves=8, leaf_dtype='bf16')
        model = api.build(args.model, host='eager', placement=placement, device=device)
        print(f'rank{rank}: full decoder loaded; local MLA heads={model.lm.layers[0].mixer.num_q_heads}', flush=True)

        def context(lengths):
            offsets = [0]
            for n in lengths:
                offsets.append(offsets[-1] + n)
            return SequenceContext(torch.cat([torch.arange(n, device=device) for n in lengths]),
                torch.tensor(offsets, device=device, dtype=torch.int32), max(lengths))

        score_rows = []
        for record in engine['rows']:
            full = record['prompt'] + record['generated']
            ids = torch.tensor(full[:-1], device=device)
            with torch.no_grad():
                hidden = model(model.embed_input_ids(ids), context([len(ids)])).hidden
                scores = model.compute_logprobs(model.compute_logits(hidden), torch.tensor(full[1:], device=device))
            actual = scores[len(record['prompt']) - 1:].float().cpu()
            expected = torch.tensor(record['logprobs'], dtype=torch.float32)
            score_rows.append(dict(prompt=record['prompt'], generated=record['generated'], actual=actual.tolist(), expected=expected.tolist(), exact=torch.equal(actual.view(torch.int32), expected.view(torch.int32))))
        if args.forward_only:
            report = dict(rank=rank, tp=world, etp=world, rows=score_rows, trainer_engine_exact=all(r['exact'] for r in score_rows), peak_memory_bytes=torch.cuda.max_memory_allocated())
            reports = [None] * world
            dist.all_gather_object(reports, report)
            if rank == 0:
                Path(args.output).write_text(json.dumps(dict(model=args.model, ranks=reports), indent=2))
                print(json.dumps(reports), flush=True)
            assert all(r['trainer_engine_exact'] for r in reports), 'TP trainer score mismatch; see receipt'
            return
        assert all(r['exact'] for r in score_rows), (rank, score_rows)
        print(f'rank{rank}: trainer/engine generated scores exact; starting full backward', flush=True)
        model.zero_grad(set_to_none=True)
        ids = torch.tensor([151331, 42, 151331, 43], device=device)
        targets = torch.tensor([42, 43, 44, 45], device=device)
        hidden = model(model.embed_input_ids(ids), context([2, 2])).hidden
        loss = -model.compute_logprobs(model.compute_logits(hidden), targets).mean()
        loss.backward()
        sum_over_tp_grads(model)
        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        missing = [name for name, p in trainable if p.grad is None]
        assert not missing, missing[:10]
        grads = [p.grad for _, p in trainable]
        assert torch.stack([torch.isfinite(g).all() for g in grads]).all().item()
        norm = torch.stack([n.double() for n in torch._foreach_norm(grads)]).square().sum().sqrt().item()
        assert norm > 0 and torch.isfinite(loss).item()
        report = dict(rank=rank, tp=world, etp=world, layers=len(model.lm.layers),
            local_mla_heads=model.lm.layers[0].mixer.num_q_heads, trainer_engine_exact=True,
            full_backward=True, trainable_tensors=len(trainable), gradient_tensors=len(grads),
            gradient_norm=norm, loss=loss.item(), peak_memory_bytes=torch.cuda.max_memory_allocated())
        reports = [None] * world
        dist.all_gather_object(reports, report)
        if rank == 0:
            Path(args.output).write_text(json.dumps(dict(model=args.model, ranks=reports), indent=2))
            engine.update(phase='complete', trainer_engine_exact=True, trainer_tp=world,
                          tp1_reference_exact=True, full_backward_receipt=args.output)
            Path(args.engine_receipt).write_text(json.dumps(engine, indent=2))
            print(json.dumps(reports), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
