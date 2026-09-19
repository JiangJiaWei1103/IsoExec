"""Rank-local BF16 serving MoE benchmark: native vLLM versus IsoExec.

Run each backend in a fresh process, on the same idle GPU. Input generation is
identical and seeded independently of backend imports. CUDA events measure GPU
elapsed time, including device idle gaps in eager mode. CUDA graph timing is the
primary serving measurement. No router projection, top-k computation, shared
expert, weight preparation, or inter-GPU communication is timed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['isoexec', 'sm90', 'triton', 'cutlass'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokens', default='1,8,32,128,512,2048')
    p.add_argument('--cases', default='qwen_tp1,qwen_tp4,qwen_tp8,glm_tp1,glm_tp2,glm_tp4')
    p.add_argument('--rounds', type=int, default=20)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--tune-triton', action='store_true')
    p.add_argument('--iso-block-m', type=int)
    p.add_argument('--configs-from', type=Path)
    p.add_argument('--cutlass-no-tune', action='store_true')
    p.add_argument('--profile', action='store_true', help='Export five graph replays as a CUDA kernel trace')
    p.add_argument('--diagnostic-iso-leaves', type=int, help='Diagnostic only: changes the IsoExec numerical contract')
    args = p.parse_args()
    selected_configs = {}
    if args.configs_from:
        selected_configs = {(r['case'],r['tokens']):r.get('selected_config')
                            for r in map(json.loads,args.configs_from.read_text().splitlines())
                            if 'selected_config' in r}
    root = args.output.parent
    root.mkdir(parents=True, exist_ok=True)
    (root/'tmp').mkdir(exist_ok=True)
    os.environ['TMPDIR'] = str(root/'tmp')
    import tempfile
    tempfile.tempdir = str(root/'tmp')
    sys.pycache_prefix = str(root/'pycache')
    for key, sub in [('TRITON_CACHE_DIR','triton'), ('TORCHINDUCTOR_CACHE_DIR','inductor'),
                     ('XDG_CACHE_HOME','cache'), ('FLASHINFER_WORKSPACE_BASE','flashinfer'),
                     ('CUDA_CACHE_PATH','cuda'), ('TORCH_EXTENSIONS_DIR','extensions')]:
        os.environ.setdefault(key, str(root / sub))
    os.environ['VLLM_BATCH_INVARIANT'] = '1' if args.backend in ('isoexec', 'sm90') else '0'
    os.environ['ISOEXEC_MOE_BLOCK_M'] = str(args.iso_block_m or 64)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    os.environ.setdefault('CUDA_HOME', '/usr/local/cuda')
    os.environ['PATH'] = os.environ['CUDA_HOME']+'/bin:'+os.environ['PATH']
    # Production IsoExec integer/permutation optimizations. No global ATen
    # replacements are installed, so the native process is never contaminated.
    for key in ['ISOEXEC_MOE_CHUNK_SORT', 'ISOEXEC_MOE_COMBINE_SORT', 'ISOEXEC_MOE_COMBINE_FOLD_ROUND']:
        os.environ[key] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import vllm
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)

    configs = {
        'qwen': '/mnt/local_store/isoexec-bringup/models/Qwen3.5-35B-A3B-Base/config.json',
        'glm': '/mnt/local_store/models/GLM-4.7-Flash/config.json',
    }
    meta = dict(backend=args.backend, torch=torch.__version__, vllm=vllm.__version__,
                vllm_path=vllm.__file__, gpu=torch.cuda.get_device_name(),
                rounds=args.rounds, repeats=args.repeats, warmup=args.warmup,
                dtype='bfloat16', batch_invariant=os.environ['VLLM_BATCH_INVARIANT'],
                scope='precomputed routes -> dispatch/experts/combine -> bf16 rank-local output',
                excludes=['router GEMM/topk', 'shared expert', 'cross-rank communication', 'weight preparation'],
                seed=20260914, iso_block_m=args.iso_block_m or 64,
                tune_triton=args.tune_triton)
    import subprocess
    meta['gpu_uuid'] = subprocess.check_output([
        'nvidia-smi','-i',os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0],
        '--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    meta['isoexec_commit'] = subprocess.check_output(
        ['git','-C',str(Path(__file__).resolve().parents[1]),'rev-parse','HEAD'],text=True).strip()
    print(json.dumps({'metadata':meta}), flush=True)
    args.output.write_text(json.dumps({'metadata':meta})+'\n')

    if args.backend == 'triton':
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        from vllm.model_executor.layers.fused_moe import override_config
    elif args.backend == 'cutlass':
        from vllm.utils.flashinfer import flashinfer_cutlass_fused_moe
        from flashinfer import autotune
    elif args.backend == 'sm90':
        from isoexec.ops.moe_sm90 import moe as sm90_moe
    else:
        from isoexec.common.moe.routing import RoutingResult
        from isoexec.ops.moe.moe_fused_experts import engine_expert_mlp_fused, engine_fused_experts_counts
        from isoexec.ops.moe.moe_combine_backward import fused_combine

    def measure(fn, repeats):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.rounds)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.rounds)]
        torch.cuda.synchronize()
        for a,b in zip(starts, ends):
            a.record()
            for _ in range(repeats):
                fn()
            b.record()
        torch.cuda.synchronize()
        vals = [a.elapsed_time(b)*1000/repeats for a,b in zip(starts,ends)]
        return dict(mean_us=statistics.mean(vals), median_us=statistics.median(vals),
                    std_us=statistics.stdev(vals), min_us=min(vals), max_us=max(vals), samples_us=vals)

    def digest(*tensors):
        h = hashlib.sha256()
        for t in tensors:
            flat = t.flatten()
            # Full activations and routes; bounded samples of huge weights.
            if flat.numel() > 1000000:
                flat = torch.cat([flat[:4096], flat[-4096:]])
            h.update(flat.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()

    @torch.no_grad()
    def reference(x,w1,w2,ids,probs):
        # Independent FP32 algebraic reference on two tokens. The two serving
        # paths deliberately differ in rounding and weight placement.
        n=min(2,x.shape[0]); k=ids.shape[1]
        xx=x[:n].float().repeat_interleave(k,0).unsqueeze(-1)
        ii=ids[:n].flatten().long()
        gu=torch.bmm(w1[ii].float(),xx).squeeze(-1)
        g,u=gu.chunk(2,dim=-1)
        a=torch.nn.functional.silu(g)*u
        out=torch.bmm(w2[ii].float(),a.unsqueeze(-1)).squeeze(-1)
        return (out.reshape(n,k,-1)*probs[:n,:,None]).sum(1)

    with torch.no_grad():
      for case in args.cases.split(','):
        model,tp_s=case.split('_tp'); tp=int(tp_s)
        cfg=json.loads(Path(configs[model]).read_text()); cfg=cfg.get('text_config',cfg)
        E=int(cfg.get('num_experts',cfg.get('n_routed_experts')))
        H=int(cfg['hidden_size']); full_i=int(cfg['moe_intermediate_size']); I=full_i//tp
        k=int(cfg['num_experts_per_tok']); leaves=8//tp
        if args.backend=='isoexec' and args.diagnostic_iso_leaves is not None:
            leaves=args.diagnostic_iso_leaves
        g=torch.Generator(device='cuda').manual_seed(20260914+(0 if model=='qwen' else 1000)+tp)
        w1=(torch.randn(E,2*I,H,device='cuda',dtype=torch.bfloat16,generator=g)*0.02).contiguous()
        w2=(torch.randn(E,H,I,device='cuda',dtype=torch.bfloat16,generator=g)*0.02).contiguous()
        weight_digest=digest(w1,w2)
        if args.backend=='cutlass':
            # Exactly the native vLLM CUTLASS weight-loading transform.
            fi_w1=torch.cat(w1.chunk(2,dim=1)[::-1],dim=1).contiguous()
        for T in map(int,args.tokens.split(',')):
          row=dict(case=case, tokens=T, experts=E, hidden=H, intermediate_full=full_i,
                   intermediate_local=I, topk=k, tp=tp, local_leaves=leaves, weight_digest=weight_digest)
          graph=None; fn=None
          try:
            gen=torch.Generator(device='cuda').manual_seed(20260914+T*13+(0 if model=='qwen' else 1000)+tp)
            x=(torch.randn(T,H,device='cuda',dtype=torch.bfloat16,generator=gen)*0.5).contiguous()
            logits=torch.randn(T,E,device='cuda',dtype=torch.float32,generator=gen)
            if model=='qwen':
                vals,ids=torch.topk(logits,k,dim=-1)
                probs=torch.softmax(vals,dim=-1)
            else:
                scores=logits.sigmoid()
                bias=torch.randn(E,device='cuda',generator=gen)*0.05
                ids=torch.topk(scores+bias,k,dim=-1).indices
                sel=scores.gather(1,ids)
                probs=(sel/(sel.sum(-1,keepdim=True)+1e-20))*float(cfg['routed_scaling_factor'])
            ids=ids.to(torch.int32).contiguous(); probs=probs.contiguous()
            row['input_digest']=digest(x,ids,probs)
            counts=torch.bincount(ids.flatten().long(),minlength=E)
            row['active_experts']=int((counts>0).sum().item())
            row['padded_rows_by_block_m']={str(m):int(((counts+m-1)//m*m).sum().item())
                                          for m in (16,32,64,128)}
            ref=reference(x,w1,w2,ids,probs)
            if args.backend=='triton':
                native_config=[selected_configs.get((case,T))]
                row['selected_config']=native_config[0]
                def fn():
                    with override_config(native_config[0]):
                        return fused_experts(x,w1,w2,probs,ids)
                if args.tune_triton:
                    candidates=[None]+[
                        dict(BLOCK_SIZE_M=m,BLOCK_SIZE_N=n,BLOCK_SIZE_K=kk,
                             GROUP_SIZE_M=1,SPLIT_K=1,num_warps=nw,num_stages=st)
                        for m,n,kk,nw,st in [
                            (16,32,64,4,3),(16,64,64,4,3),(16,64,128,4,4),
                            (16,128,64,4,3),(32,64,64,4,3),(32,128,64,4,3),
                            (64,64,32,4,3),(64,128,64,8,3),(128,128,64,8,3)]]
                    trials=[]
                    for candidate in candidates:
                        native_config[0]=candidate
                        try:
                            for _ in range(3): fn()
                            torch.cuda.synchronize()
                            cg=torch.cuda.CUDAGraph()
                            with torch.cuda.graph(cg): cy=fn()
                            for _ in range(5): cg.replay()
                            timing=measure(cg.replay,3)
                            trials.append(dict(config=candidate,mean_us=timing['mean_us']))
                            del cg,cy
                        except Exception as exc:
                            trials.append(dict(config=candidate,error=repr(exc)))
                    valid=[r for r in trials if 'mean_us' in r]
                    if not valid: raise RuntimeError('All native tuning candidates failed')
                    best=min(valid,key=lambda r:r['mean_us'])
                    native_config[0]=best['config']
                    row['tuning']=trials
                    row['selected_config']=best['config']
            elif args.backend=='cutlass':
                fi_out=torch.empty_like(x)
                def fn():
                    result=flashinfer_cutlass_fused_moe(input=x,token_selected_experts=ids,
                        token_final_scales=probs,fc1_expert_weights=fi_w1,fc2_expert_weights=w2,
                        output=fi_out,output_dtype=torch.bfloat16,quant_scales=[],
                        tp_size=tp,tp_rank=0,ep_size=1,ep_rank=0)
                    return fi_out
                tactic_cache=root/f'cutlass_tactics_{case}.json'
                if args.cutlass_no_tune and not tactic_cache.exists():
                    raise RuntimeError(f'Missing tuned CUTLASS cache: {tactic_cache}')
                with autotune(tune_mode=not args.cutlass_no_tune,cache=str(tactic_cache)):
                    fn()
                row['autotuned']=True
                row['tactic_cache']=str(tactic_cache)
            elif args.backend=='sm90':
                def fn():
                    return sm90_moe(x,w1,w2,ids,probs,leaves=leaves)
            else:
                routing=RoutingResult(ids,probs,None)
                def refuse(*a,**kw):
                    raise RuntimeError('IsoExec fused path declined: '+str(engine_fused_experts_counts()))
                expert=engine_expert_mlp_fused(refuse,default_leaves=leaves)
                def fn():
                    z=expert(x,routing,w1,w2,n_leaves=leaves)
                    y=fused_combine(z.rows,z.extra,T,rows=z.combine_rows)
                    return y.to(torch.bfloat16)
            for _ in range(args.warmup):
                y=fn()
            torch.cuda.synchronize()
            if not torch.isfinite(y).all().item():
                raise RuntimeError('nonfinite output')
            delta=y[:ref.shape[0]].float()-ref
            row['reference_relative_rmse']=(delta.square().mean().sqrt()/ref.square().mean().sqrt()).item()
            row['reference_max_abs']=delta.abs().max().item()
            if row['reference_relative_rmse'] > 0.04:
                raise RuntimeError('reference error exceeds 4% relative RMSE; possible layout bug')
            # Save a small cross-backend numerical receipt, outside timing.
            sample_path=root/f'{args.output.stem}_{case}_t{T}_sample.pt'
            torch.save(dict(output=y[:2].cpu(),reference=ref.cpu()),sample_path)
            row['sample_path']=str(sample_path)
            row['eager']=measure(fn,1)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3): fn()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                graph_y=fn()
            for _ in range(10): graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(y,graph_y):
                row['graph_vs_eager_max_abs']=(y.float()-graph_y.float()).abs().max().item()
            row['graph']=measure(graph.replay,args.repeats)
            if args.profile:
                trace_path=root/f'{args.output.stem}_{case}_t{T}_trace.json'
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(5): graph.replay()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(trace_path))
                row['trace_path']=str(trace_path)
            if args.backend=='isoexec': row['fused_census']=engine_fused_experts_counts()
          except Exception as exc:
            import traceback
            row['error']=repr(exc)
            traceback.print_exc()
          with args.output.open('a') as f: f.write(json.dumps(row)+'\n')
          print(json.dumps(row),flush=True)
          if graph is not None: del graph
          fn=None
          gc.collect()
        del w1,w2
        if args.backend=='cutlass': del fi_w1
        gc.collect(); torch.cuda.empty_cache()


if __name__=='__main__':
    main()
