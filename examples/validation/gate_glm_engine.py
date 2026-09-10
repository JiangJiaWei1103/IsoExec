"""GLM vLLM/eager score gate with process-separated model lifetimes.

Run --phase engine then --phase reference against the same --output artifact.
This lets the real 30B checkpoint fit one exclusively assigned H100.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--phase', choices=['engine', 'reference'], required=True)
    p.add_argument('--graphs', action='store_true')
    p.add_argument('--tp', type=int, default=1)
    p.add_argument('--sleep', action='store_true', help='test level-1 sleep and staged weights/KV wake')
    p.add_argument('--weight-update', action='store_true', help='copy a changed complete logical policy into captured storage')
    p.add_argument('--prompts', help='JSON artifact containing prompts token-ID lists')
    p.add_argument('--max-tokens', type=int, default=3)
    args = p.parse_args()
    prompts = json.loads(Path(args.prompts).read_text())['prompts'] if args.prompts else [[151331, 151333, 198, 9707, 11], [151331, 42, 43]]
    prompts = [row['input_ids'] if isinstance(row, dict) else row for row in prompts]
    if not prompts or any(not row or any(not isinstance(token, int) for token in row) for row in prompts):
        p.error('prompts must contain nonempty integer token-ID sequences')
    capacity = max(128, max(map(len, prompts)) + args.max_tokens)
    import torch
    from isoexec import api
    from isoexec.models import config_for
    if args.phase == 'engine':
        from vllm import LLM, SamplingParams
        kwargs = dict(model=args.model, tokenizer=args.model, dtype='bfloat16', tensor_parallel_size=args.tp,
            trust_remote_code=True, max_model_len=capacity, max_num_seqs=2, max_num_batched_tokens=capacity * len(prompts) if args.prompts else 128,
            kv_cache_memory_bytes=256 << 20, gpu_memory_utilization=.95, disable_log_stats=True)
        if args.sleep:
            kwargs['enable_sleep_mode'] = True
        if args.graphs:
            kwargs['compilation_config'] = {'cudagraph_capture_sizes': [1, 2], 'cudagraph_num_of_warmups': 1}
        kwargs.update(api.register('vllm', cfg=config_for(args.model), model=args.model, engine_kwargs=kwargs,
                                   cudagraph_mode='FULL_DECODE_ONLY' if args.graphs else 'NONE'))
        llm = LLM(**kwargs)
        if args.graphs:
            # Count the public CUDA graph replay boundary after warmup/capture;
            # a configured mode alone is not evidence that decode used graphs.
            def install_replay_counter(worker):
                worker._glm_graph_replays = []
                worker._glm_original_replay = torch.cuda.CUDAGraph.replay
                def counted_replay(graph):
                    worker._glm_graph_replays.append(id(graph))
                    return worker._glm_original_replay(graph)
                torch.cuda.CUDAGraph.replay = counted_replay
            llm.collective_rpc(install_replay_counter)
        params = SamplingParams(temperature=0, max_tokens=args.max_tokens, logprobs=1, ignore_eos=True)
        batch = llm.generate([{'prompt_token_ids': ids} for ids in prompts], params, use_tqdm=False)
        result = []
        for ids, output in zip(prompts, batch):
            generated = output.outputs[0]
            result.append(dict(prompt=ids, generated=list(generated.token_ids),
                logprobs=[entry[token].logprob for token, entry in zip(generated.token_ids, generated.logprobs)]))
        singles = [llm.generate([{'prompt_token_ids': ids}], params, use_tqdm=False)[0] for ids in prompts]
        for record, single in zip(result, singles):
            generation = single.outputs[0]
            record['solo_generated'] = list(generation.token_ids)
            record['solo_logprobs'] = [entry[token].logprob for token, entry in zip(generation.token_ids, generation.logprobs)]
            record['batch_solo_exact'] = record['solo_generated'] == record['generated'] and record['solo_logprobs'] == record['logprobs']
        receipt = dict(model=args.model, phase='engine', engine_batch_equal=all(r['batch_solo_exact'] for r in result), graphs=args.graphs, tp=args.tp, rows=result)
        if args.sleep:
            torch.cuda.synchronize()
            free_before, total_bytes = torch.cuda.mem_get_info()
            llm.sleep(level=1)
            torch.cuda.synchronize()
            free_asleep = torch.cuda.mem_get_info()[0]
            llm.wake_up(tags=['weights'])
            llm.wake_up(tags=['kv_cache', 'scheduling'])
            woke = llm.generate([{'prompt_token_ids': ids} for ids in prompts], params, use_tqdm=False)
            for record, output in zip(result, woke):
                generation = output.outputs[0]
                assert list(generation.token_ids) == record['generated']
                assert [entry[token].logprob for token, entry in zip(generation.token_ids, generation.logprobs)] == record['logprobs']
            receipt.update(sleep_wake_exact=True, sleep_freed_bytes=free_asleep - free_before,
                           sleep_remaining_bytes=total_bytes - free_asleep)
        if args.weight_update:
            factor = 1.125

            def update_policy(worker):
                wrapper = worker.model_runner.model
                parameters = list(wrapper.core_model.named_parameters())
                wrapper.load_weights((name, parameter.detach().mul(factor)) for name, parameter in parameters)
                assert wrapper.load_report['native'] == len(parameters)
                return len(parameters)

            counts = llm.collective_rpc(update_policy)
            updated = llm.generate([{'prompt_token_ids': ids} for ids in prompts], params, use_tqdm=False)
            changed = []
            for ids, output in zip(prompts, updated):
                generation = output.outputs[0]
                changed.append(dict(prompt=ids, generated=list(generation.token_ids),
                    logprobs=[entry[token].logprob for token, entry in zip(generation.token_ids, generation.logprobs)]))
            assert changed != result, 'changed policy did not alter any generated score'
            for record in changed:
                single = llm.generate([{'prompt_token_ids': record['prompt']}], params, use_tqdm=False)[0].outputs[0]
                assert list(single.token_ids) == record['generated']
                assert [entry[token].logprob for token, entry in zip(single.token_ids, single.logprobs)] == record['logprobs']
            receipt.update(pre_update_rows=result, rows=changed, weight_scale=factor, weight_update_counts=counts)
        if args.graphs:
            def collect_replay_counter(worker):
                torch.cuda.CUDAGraph.replay = worker._glm_original_replay
                return {'replays': len(worker._glm_graph_replays),
                        'distinct': len(set(worker._glm_graph_replays))}
            counts = llm.collective_rpc(collect_replay_counter)
            assert all(row['replays'] for row in counts), 'a worker never replayed a CUDA graph'
            receipt['graph_replays_by_rank'] = counts
            receipt['graph_replays'] = sum(row['replays'] for row in counts)
            receipt['distinct_graphs_replayed'] = sum(row['distinct'] for row in counts)
    else:
        from isoexec.runtimes.eager.host import install_trainer_kernels
        from isoexec.schema import Axis, Placement, SequenceContext
        receipt = json.loads(Path(args.output).read_text())
        install_trainer_kernels(args.model)
        axis = Axis(1, 0, None)
        placement = Placement(tp=axis, ep=axis, dp=axis, pp=axis, etp=axis, cp=axis, side='trainer', leaves=8)
        model = api.build(args.model, host='eager', placement=placement, device='cuda')
        if 'weight_scale' in receipt:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.mul_(receipt['weight_scale'])
        for record in receipt['rows']:
            full = record['prompt'] + record['generated']
            ids = torch.tensor(full[:-1], device='cuda')
            seq = SequenceContext(torch.arange(len(ids), device='cuda'),
                torch.tensor([0, len(ids)], device='cuda', dtype=torch.int32), len(ids))
            with torch.no_grad():
                logits = model.compute_logits(model(model.embed_input_ids(ids), seq).hidden)
                scores = model.compute_logprobs(logits, torch.tensor(full[1:], device='cuda'))
            actual = scores[len(record['prompt']) - 1:].float().cpu()
            expected = torch.tensor(record['logprobs'], dtype=torch.float32)
            record['trainer_engine_exact'] = torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            record['trainer_logprobs'] = actual.tolist()
        receipt.update(phase='complete', trainer_engine_exact=all(r['trainer_engine_exact'] for r in receipt['rows']))
    Path(args.output).write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)
    assert receipt['engine_batch_equal'], 'batch/solo mismatch; inspect saved receipt'
    if args.phase == 'reference':
        assert receipt['trainer_engine_exact'], 'trainer/engine mismatch; inspect saved receipt'


if __name__ == '__main__':
    main()
