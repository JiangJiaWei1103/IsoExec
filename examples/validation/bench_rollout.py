"""Rollout benchmark + op-by-op profile for the unified-model vLLM host: where does a decode step's time go?

The production loop's `timing/generate` is the number this exists to explain. It builds the SAME
engine the production launcher builds (`api.register("vllm", ...)` + the 35B
recipe's flag set), runs a fixed synthetic rollout (`--prompts` sequences x `--max-tokens` decoded
tokens, `ignore_eos` so every sequence runs the full length), and reports:

    prefill_s        wall of a max_tokens=1 generate over the same prompts (prefill + 1 decode)
    decode_s         wall of the full generate minus that, i.e. the decode-only cost
    tok_per_s        decoded tokens / decode_s
    ms_per_step      decode_s / (max_tokens - 1), the per-step number to compare against the graph

With `--profile` the same two windows are captured with vLLM's torch profiler (`profiler_config`,
one trace per worker per window under `--profile-dir`): window 0 is the max_tokens=1 PREFILL generate,
window 1 the max_tokens=--profile-tokens FULL generate over the same prompts, so
`profile_engine_kernels.py` can derive decode = full - prefill per kernel name and align two engines
(ours vs the bridge's `bench_bridge_rollout.py`) category by category. `windows.json` in the profile
dir records the window order, token counts and walls.

    source /mnt/local_store/isoexec-bringup/env.sh
    $PY examples/validation/bench_rollout.py --ckpt <35B> --tp 8 --cudagraph \
        --prompt-mix loguniform:200:4000 --prompts 512 --max-tokens 65 \
        --profile --profile-dir /mnt/local_store/isoexec-results/prof_engine/ours \
        --out /mnt/local_store/isoexec-results/prof_engine/ours.json

`--cudagraph` asks the engine for CUDA graphs the way the production recipe does (CompilationMode.NONE +
FULL_DECODE_ONLY, no inductor); it is the A/B arm, not a new mechanism. `--prompt-mix loguniform:lo:hi`
draws per-prompt lengths log-uniformly (the DAPO-shaped context mix); default is `--prompt-len` fixed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
import time

# The 35B production recipe's engine-relevant flag set (examples/validation/
# run_qwen35_35b_dapo_isoexec.sh). setdefault, so a caller's environment still wins.
ENGINE_ENV = {
    "ISOEXEC": "1",
    "ISOEXEC_ISOEXEC": "1",
    "ISOEXEC_GDN": "1",
    "ISOEXEC_GDN_KERNEL": "cpr",
    "ISOEXEC_GDN_NATIVE_KERNELS": "1",
    "ISOEXEC_GDN_CHUNKED_PREFILL": "1",  # production; enable_chunked_prefill=True is refused without it
    "ISOEXEC_GDN_CPR_MIN_PAGES": "1",
    "ISOEXEC_GDN_CPR_SLEEP": "1",
    "ISOEXEC_GDN_VALIDATE_ONCE": "1",
    "ISOEXEC_GDN_FUSED_OUTNORM": "1",
    "ISOEXEC_MM_CUBLASLT": "1",
    "ISOEXEC_MM_TILES": "1",
    "ISOEXEC_MM_TILES_DECODE_BUCKET": "1",
    "ISOEXEC_MM_FWD_ONLY": "1",
    "ISOEXEC_MM_FWD_ONLY_BMM": "1",
    "ISOEXEC_FUSED_ADD_NORM": "1",
    "ISOEXEC_FUSED_ROPE": "1",
    "ISOEXEC_NATIVE_NORM_MEMO": "1",
    "ISOEXEC_EXACT_VOCAB_PIPELINE": "1",
    "ISOEXEC_EXACT_SAMPLED_LOGPROBS": "1",
    "ISOEXEC_PIK": "1",
    "ISOEXEC_PIK_FASTLAUNCH": "1",
    "ISOEXEC_ENGINE_NCCL_UNPIN": "1",
    "ISOEXEC_ENGINE_NCCL_MAX_NCHANNELS": "16",
    "VLLM_BATCH_INVARIANT": "1",
}


def _log(m: str) -> None:
    print(f"[bench-rollout] {m}", flush=True)


# ------------------------------------------------------------------------------------------------------
# shared with bench_bridge_rollout.py (which builds the bridge engine and then calls these)
# ------------------------------------------------------------------------------------------------------


def add_rollout_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=512)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--prompt-mix", default="", help="loguniform:lo:hi -> per-prompt lengths (DAPO-shaped)")
    ap.add_argument("--max-tokens", type=int, default=129)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--cudagraph", action="store_true", help="ask vLLM for CUDA graphs (mode NONE + FULL_DECODE_ONLY)")
    ap.add_argument("--cudagraph-mode", default="FULL_DECODE_ONLY")
    ap.add_argument("--profile", action="store_true", help="torch-profile the prefill and full windows")
    ap.add_argument("--profile-tokens", type=int, default=9)
    ap.add_argument(
        "--profile-stack",
        action="store_true",
        help="record python stacks + op shapes in the profile (attribution runs; eager only -- a graph replay has no launch record)",
    )
    ap.add_argument("--profile-dir", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default="")


def prompt_lengths(args) -> list[int]:
    if args.prompt_mix:
        kind, lo, hi = args.prompt_mix.split(":")
        assert kind == "loguniform", args.prompt_mix
        lo, hi = int(lo), int(hi)
        import random

        rng = random.Random(args.seed)
        return [int(round(math.exp(rng.uniform(math.log(lo), math.log(hi))))) for _ in range(args.prompts)]
    return [args.prompt_len] * args.prompts


def make_prompts(args, vocab: int) -> list[dict]:
    import torch

    g = torch.Generator().manual_seed(args.seed)
    return [{"prompt_token_ids": torch.randint(0, vocab, (n,), generator=g).tolist()} for n in prompt_lengths(args)]


def profiler_kwargs(args) -> dict:
    """vLLM >= 0.11 drives the torch profiler from `profiler_config`, not VLLM_TORCH_PROFILER_DIR."""
    if not args.profile:
        return {}
    pdir = args.profile_dir or os.path.join(os.path.dirname(args.out or "."), "prof")
    os.makedirs(pdir, exist_ok=True)
    return {
        "profiler_config": {
            "profiler": "torch",
            "torch_profiler_dir": pdir,
            "torch_profiler_with_stack": bool(args.profile_stack),
            "torch_profiler_record_shapes": bool(args.profile_stack),
            "torch_profiler_use_gzip": True,
            # Raw traces are summarized below; avoid the worker's expensive key_averages table.
            "torch_profiler_dump_cuda_time_total": False,
        }
    }


def run_rollout(llm, args, prompts: list[dict], report: dict) -> dict:
    from vllm import SamplingParams

    n_prompts = len(prompts)

    def run(max_tokens: int) -> float:
        sp = SamplingParams(
            max_tokens=max_tokens, temperature=1.0, top_p=1.0, seed=args.seed, ignore_eos=True, logprobs=1
        )
        t = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        assert n == max_tokens * n_prompts, f"expected {max_tokens * n_prompts} decoded tokens, got {n}"
        return dt

    _log("warmup ...")
    warmup_tokens = list(dict.fromkeys([1, args.max_tokens] + ([args.profile_tokens] if args.profile else [])))
    for max_tokens in warmup_tokens:
        run(max_tokens)
    report["warmup_tokens"] = warmup_tokens
    rows = []
    for r in range(args.repeats):
        pre = run(1)
        full = run(args.max_tokens)
        steps = args.max_tokens - 1
        dec = full - pre
        rows.append(
            {
                "prefill_s": round(pre, 3),
                "full_s": round(full, 3),
                "decode_s": round(dec, 3),
                "decode_steps": steps,
                "ms_per_step": round(1000 * dec / steps, 2),
                "tok_per_s": round(n_prompts * steps / dec, 1),
            }
        )
        _log(f"repeat {r}: {rows[-1]}")
    report["repeats"] = rows
    report["median_ms_per_step"] = st.median(r["ms_per_step"] for r in rows)
    report["median_tok_per_s"] = st.median(r["tok_per_s"] for r in rows)
    report["median_prefill_s"] = st.median(r["prefill_s"] for r in rows)
    report["prompt_tokens"] = sum(len(p["prompt_token_ids"]) for p in prompts)

    if args.profile:
        pdir = args.profile_dir or os.path.join(os.path.dirname(args.out or "."), "prof")
        windows = []
        for i, mt in enumerate((1, args.profile_tokens)):
            _log(f"profiling window {i}: max_tokens={mt} ...")
            llm.start_profile()
            dt = run(mt)
            llm.stop_profile()
            time.sleep(3)  # let the trace handlers flush before the next window starts
            windows.append({"window": i, "max_tokens": mt, "wall_s": round(dt, 3), "decoded": mt * n_prompts})
        man = {
            "windows": windows,
            "decode_steps": args.profile_tokens - 1,
            "prompts": n_prompts,
            "prompt_tokens": report["prompt_tokens"],
            "engine": report.get("engine_label", ""),
        }
        with open(os.path.join(pdir, "windows.json"), "w") as fh:
            json.dump(man, fh, indent=1)
        report["profile_dir"] = pdir
        report["profile_windows"] = windows
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from profile_engine_kernels import print_report, summarize_dir

            time.sleep(5)
            s = summarize_dir(pdir, args.profile_tokens - 1)
            print_report([(report.get("engine_label", "engine"), s)], top=30, decode_steps=args.profile_tokens - 1)
            report["profile_by_cat"] = {w: v["by_cat_mean_us"] for w, v in s["windows"].items()}
        except Exception as e:  # noqa: BLE001 -- the traces are on disk; summarizing is a convenience
            _log(f"summary skipped: {type(e).__name__}: {e}")
    return report


def finish(report: dict, args) -> None:
    _log(json.dumps({k: v for k, v in report.items() if k not in ("engine_kwargs", "profile_by_cat")}, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        _log(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    add_rollout_args(ap)
    args = ap.parse_args()

    for k, v in ENGINE_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("ISOEXEC_MODEL_PATH", args.ckpt)
    os.environ.setdefault("ISOEXEC_ENGINE_TP", str(args.tp))
    os.environ.setdefault("ISOEXEC_ENGINE_EP", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2

    from isoexec import api
    from isoexec.runtimes.vllm.wrapper import (
        model_config_for,
    )

    cfg = model_config_for(args.ckpt)

    kwargs = dict(
        model=args.ckpt,
        tokenizer=args.ckpt,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=True,
        disable_log_stats=True,
        disable_custom_all_reduce=True,  # production (vllm_engine.py): pik owns the row-parallel reduce
        # production is a sleepable colocated engine; without this vLLM's memory profiler attributes the
        # weight / pool allocations differently and reports a NEGATIVE KV budget at 0.55 (-9.64 GiB where
        # the sleep-mode engine of engine_sleep_wake_loop.py gets +20.94 GiB on the same model/TP)
        enable_sleep_mode=True,
    )
    if args.tp > 1:
        kwargs["distributed_executor_backend"] = "mp"
    if args.cudagraph:
        cc = dict(kwargs.get("compilation_config") or {})
        if args.max_num_seqs > 512:
            cc.setdefault("max_cudagraph_capture_size", args.max_num_seqs)
        cc.setdefault("cudagraph_num_of_warmups", 1)
        kwargs["compilation_config"] = cc
    kwargs.update(
        api.register(
            "vllm",
            cfg=cfg,
            model=args.ckpt,
            engine_kwargs=kwargs,
            enable_chunked_prefill=True,  # production: GDN chunked prefill under cpr
            cudagraph_mode=args.cudagraph_mode if args.cudagraph else "NONE",
        )
    )
    kwargs.update(profiler_kwargs(args))

    report = {"args": vars(args), "engine_label": "ours", "engine_kwargs": {k: str(v) for k, v in kwargs.items()}}
    from vllm import LLM

    t0 = time.time()
    llm = LLM(**kwargs)
    report["engine_start_s"] = round(time.time() - t0, 1)
    _log(f"engine up in {report['engine_start_s']}s")

    prompts = make_prompts(args, cfg.vocab)
    run_rollout(llm, args, prompts, report)
    finish(report, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
