"""Cheap repro for the intermittent engine fault, and an engine-only A/B for `timing/generate`.

Production (`run_qwen35_35b_dapo_isoexec.sh`) reaches a generate once every ~80 minutes: build both
halves, generate ~29 min, train ~50 min, sleep/wake, generate again. Six engine deaths so far --
`CUDA error: Invalid access of peer GPU memory over nvlink` (cudaErrorContained, sticky), 330-1375 s
into a generate, always observed on the engine's TP NCCL group, with AND without a channel plan
(ISOEXEC-STATUS 31.2). The trainer's forward/backward is not needed to reach that state: only a
colocated process holding communicators and memory, a sleep, a wake, and a DAPO-shaped generate.

This loop builds the SAME engine the production launcher builds (core_model plugin, TP=8, FULL_DECODE_ONLY
capture, gpu_memory_utilization 0.55, max_model_len 10240, sleep mode) and then cycles

    sleep(level=1) -> [stand-in traffic + transient memory on every GPU] -> wake_up(weights)
    -> wake_up(kv_cache) -> generate(DAPO-shaped mix)

recording per cycle the generate wall, decoded tokens, and a sha256 over every request's token ids and
sampled logprobs. The prompt set and every per-request seed are fixed, so the digest is comparable
ACROSS CYCLES (bitwise stability through sleep/wake) and ACROSS ARMS (transport neutrality: run once
with ISOEXEC_PIK_P2P=0 and once with =1; the digests must match to the bit). A dead engine ends
the run with the fault text, cycle index and seconds-into-generate in the report.

The stand-in is one process per GPU, started AFTER the engine is built (as production's trainer is):
it holds tp (4-rank, max_ctas=8) and ep (8-rank, max_ctas=16) NCCL groups under the trainer's channel
pin, keeps `--standin-gib` resident, and during every engine sleep window allocates a further
`--standin-transient-gib` and drives all_gather / all_to_all / all_reduce traffic on those groups.

    source /mnt/local_store/isoexec-bringup/env.sh
    ISOEXEC_PIK_P2P=0 $PY examples/validation/engine_sleep_wake_loop.py --ckpt <35B> \
        --cycles 8 --out /mnt/local_store/isoexec-results/swloop_nccl.json
    ISOEXEC_PIK_P2P=1 $PY examples/validation/engine_sleep_wake_loop.py --ckpt <35B> \
        --cycles 8 --out /mnt/local_store/isoexec-results/swloop_p2p.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench_rollout import (
    ENGINE_ENV,  # noqa: E402  -- the production engine flag set, setdefault
)


def _log(m: str) -> None:
    print(f"[swloop {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------------------------------
# stand-in: the colocated communicator holder
# ----------------------------------------------------------------------------------------------------
def _standin_main(rank: int, world: int, port: int, state, resident_gib: float, transient_gib: float, log_path: str):
    """One per GPU. state: 0 idle, 1 = engine sleeping (drive traffic), 2 = exit."""
    os.environ.setdefault("NCCL_ALGO", "allreduce:tree")
    os.environ.setdefault("NCCL_MIN_NCHANNELS", "1")
    os.environ.setdefault("NCCL_MAX_NCHANNELS", "1")
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    import torch
    import torch.distributed as dist

    def say(m):
        with open(log_path, "a") as fh:
            fh.write(f"[standin r{rank} {time.strftime('%H:%M:%S')}] {m}\n")

    try:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)

        def opts(ctas: int):
            o = dist.ProcessGroupNCCL.Options()
            o.config.min_ctas = ctas
            o.config.max_ctas = ctas
            return o

        # production trainer mesh: tp=4 (two groups), ep=8 (one group), per-group channel purchase
        tp_groups = [dist.new_group(list(range(i, i + 4)), backend="nccl", pg_options=opts(8)) for i in (0, 4)]
        tp = tp_groups[rank // 4]
        ep = dist.new_group(list(range(world)), backend="nccl", pg_options=opts(16))
        x = torch.ones(1 << 20, device=dev)
        dist.all_reduce(x, group=tp)
        dist.all_reduce(x, group=ep)
        dist.all_reduce(x)
        resident = (
            torch.empty(int(resident_gib * (1 << 30)), dtype=torch.uint8, device=dev) if resident_gib > 0 else None
        )
        say(f"up: tp/ep groups built, resident={resident_gib} GiB")
        n = 16 << 20  # 64 MiB fp32 payloads
        ag_in = torch.randn(n // 4, device=dev)
        ag_out = torch.empty(n, device=dev)
        a2a_in = torch.randn(n, device=dev)
        a2a_out = torch.empty(n, device=dev)
        transient = None
        bursts = 0
        while True:
            s = int(state.value)
            if s == 2:
                break
            if s == 1:
                if transient is None and transient_gib > 0:
                    try:
                        transient = torch.empty(int(transient_gib * (1 << 30)), dtype=torch.uint8, device=dev)
                    except Exception as e:  # noqa: BLE001
                        say(f"transient alloc failed: {e!r}")
                        transient = False
                dist.all_gather_into_tensor(ag_out, ag_in, group=tp)
                dist.all_to_all_single(a2a_out, a2a_in, group=ep)
                dist.all_reduce(ag_in, group=ep)
                torch.cuda.synchronize()
                bursts += 1
                continue
            if transient is not None:
                transient = None
                torch.cuda.empty_cache()
                say(f"released transient; bursts so far {bursts}")
            time.sleep(0.05)
        dist.barrier()
        say(f"exit; bursts={bursts}")
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001
        say(f"FAILED: {e!r}\n{traceback.format_exc()}")


class StandIn:
    def __init__(self, world: int, resident_gib: float, transient_gib: float, log_path: str):
        ctx = mp.get_context("spawn")
        self.state = ctx.Value("i", 0)
        port = 29600 + random.randint(0, 200)
        self.procs = [
            ctx.Process(
                target=_standin_main,
                args=(r, world, port, self.state, resident_gib, transient_gib, log_path),
                daemon=True,
            )
            for r in range(world)
        ]
        for p in self.procs:
            p.start()

    def sleeping(self, on: bool) -> None:
        self.state.value = 1 if on else 0

    def close(self) -> None:
        self.state.value = 2
        for p in self.procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


# ----------------------------------------------------------------------------------------------------
# DAPO-shaped workload
# ----------------------------------------------------------------------------------------------------
def make_workload(args, vocab: int):
    """Fixed prompt set + per-request max_tokens: ~15% run to the 8192 cap (production's
    max_generate_length), the rest log-uniform in [tok_min, tok_max]. Random token ids, so sampling is
    seeded per request and `ignore_eos` gives every sequence its planned length."""
    import torch
    from vllm import SamplingParams

    g = torch.Generator().manual_seed(args.seed)
    rnd = random.Random(args.seed)
    prompts, sps, planned = [], [], 0
    for i in range(args.prompts):
        plen = rnd.randint(args.prompt_min, args.prompt_max)
        if rnd.random() < args.cap_frac:
            mt = args.tok_cap
        else:
            lo, hi = math.log(args.tok_min), math.log(args.tok_max)
            mt = int(round(math.exp(rnd.uniform(lo, hi))))
        mt = min(mt, args.max_model_len - plen - 1)
        prompts.append({"prompt_token_ids": torch.randint(0, vocab, (plen,), generator=g).tolist()})
        sps.append(
            SamplingParams(max_tokens=mt, temperature=1.0, top_p=1.0, seed=args.seed + i, ignore_eos=True, logprobs=0)
        )
        planned += mt
    return prompts, sps, planned


def digest_outputs(outs) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    for o in outs:
        c = o.outputs[0]
        ids = list(c.token_ids)
        n += len(ids)
        h.update(json.dumps(ids).encode())
        if c.logprobs:
            lps = [float(next(iter(lp.values())).logprob) if lp else float("nan") for lp in c.logprobs]
            h.update(json.dumps(lps).encode())
    return h.hexdigest(), n


# ----------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--prompts", type=int, default=768)
    ap.add_argument("--prompt-min", type=int, default=200)
    ap.add_argument("--prompt-max", type=int, default=1500)
    ap.add_argument("--tok-min", type=int, default=128)
    ap.add_argument("--tok-max", type=int, default=4096)
    ap.add_argument("--tok-cap", type=int, default=8192)
    ap.add_argument("--cap-frac", type=float, default=0.15)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--no-cudagraph", action="store_true", help="eager engine (production captures FULL_DECODE_ONLY)")
    ap.add_argument(
        "--standin-gib", type=float, default=16.0, help="resident GiB per GPU in the stand-in (0 = no stand-in)"
    )
    ap.add_argument("--standin-transient-gib", type=float, default=16.0)
    ap.add_argument("--sleep-window-s", type=float, default=20.0, help="how long the engine stays asleep per cycle")
    ap.add_argument("--seed", type=int, default=20260906)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    for k, v in ENGINE_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("ISOEXEC_MODEL_PATH", args.ckpt)
    os.environ.setdefault("ISOEXEC_ENGINE_TP", str(args.tp))
    os.environ.setdefault("ISOEXEC_ENGINE_EP", "1")
    os.environ.setdefault("ISOEXEC_NCCL_PREWARM", "1")
    # production (run_qwen35_35b_dapo_isoexec.sh:494) runs chunked prefill under cpr GDN
    os.environ.setdefault("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    standin_log = os.path.splitext(args.out)[0] + "_standin.log"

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
        seed=42,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_sleep_mode=True,
        trust_remote_code=True,
        disable_log_stats=True,
        disable_custom_all_reduce=True,
    )
    if args.tp > 1:
        kwargs["distributed_executor_backend"] = "mp"
    if not args.no_cudagraph:
        kwargs["compilation_config"] = {"cudagraph_num_of_warmups": 1}
    kwargs.update(
        api.register(
            "vllm",
            cfg=cfg,
            model=args.ckpt,
            engine_kwargs=kwargs,
            enable_chunked_prefill=True,
            cudagraph_mode="NONE" if args.no_cudagraph else "FULL_DECODE_ONLY",
        )
    )
    report = {
        "args": vars(args),
        "pik_p2p_env": os.environ.get("ISOEXEC_PIK_P2P", "<unset>"),
        "engine_kwargs": {k: str(v) for k, v in kwargs.items()},
        "cycles": [],
    }

    def flush():
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1, default=str)

    from vllm import LLM

    t0 = time.time()
    llm = LLM(**kwargs)
    report["engine_start_s"] = round(time.time() - t0, 1)
    _log(f"engine up in {report['engine_start_s']}s (P2P env={report['pik_p2p_env']})")

    prompts, sps, planned = make_workload(args, cfg.vocab)
    report["planned_tokens"] = planned
    _log(f"workload: {len(prompts)} prompts, {planned} planned decode tokens")

    standin = None
    if args.standin_gib > 0 and args.tp == 8:
        standin = StandIn(8, args.standin_gib, args.standin_transient_gib, standin_log)
        time.sleep(20)
        _log(f"stand-in started (log {standin_log})")

    rc = 0
    try:
        for c in range(args.cycles):
            row: dict = {"cycle": c}
            if c > 0:
                t = time.time()
                llm.sleep(level=1)
                row["sleep_s"] = round(time.time() - t, 2)
                if standin:
                    standin.sleeping(True)
                time.sleep(args.sleep_window_s)
                if standin:
                    standin.sleeping(False)
                    time.sleep(3)
                t = time.time()
                llm.wake_up(tags=["weights"])
                row["wake_weights_s"] = round(time.time() - t, 2)
                t = time.time()
                llm.wake_up(tags=["kv_cache"])
                row["wake_kv_s"] = round(time.time() - t, 2)
            smi = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").read().split()
            row["mem_used_mib_before_generate"] = [int(x) for x in smi if x.isdigit()]
            _log(f"cycle {c}: generate ... (mem MiB {row['mem_used_mib_before_generate']})")
            t = time.time()
            try:
                outs = llm.generate(prompts, sps, use_tqdm=False)
            except BaseException as e:  # noqa: BLE001 -- the engine is dead; record and stop
                row["generate_s_until_fault"] = round(time.time() - t, 1)
                row["fault"] = repr(e)[:2000]
                report["cycles"].append(row)
                _log(f"cycle {c}: FAULT after {row['generate_s_until_fault']} s: {repr(e)[:300]}")
                rc = 3
                break
            row["generate_s"] = round(time.time() - t, 1)
            row["digest"], row["tokens"] = digest_outputs(outs)
            row["tok_per_s"] = round(row["tokens"] / row["generate_s"], 1)
            report["cycles"].append(row)
            _log(f"cycle {c}: {row}")
            flush()
        ok = [r for r in report["cycles"] if "digest" in r]
        report["digests_identical_across_cycles"] = len({r["digest"] for r in ok}) <= 1 if ok else None
        report["faults"] = sum(1 for r in report["cycles"] if "fault" in r)
        report["generate_s_median"] = sorted(r["generate_s"] for r in ok)[len(ok) // 2] if ok else None
        _log(
            f"DONE cycles_ok={len(ok)} faults={report['faults']} digests_identical={report['digests_identical_across_cycles']} "
            f"generate_s_median={report['generate_s_median']}"
        )
    finally:
        flush()
        if standin:
            standin.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
