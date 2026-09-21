#!/usr/bin/env python
"""EP gate: ``shard()`` at EP>1 on the tiny MoE oracle checkpoint -- bitwise, multi-process.

The claim under test is the one 03 section 2.3 states: **the combine order is defined over GLOBAL
expert indices, independent of which rank computed each expert**, so EP=N is BITWISE equal to EP=1.
``shard()`` at EP>1 gives each rank a contiguous global-id range ``[lo, hi)``, runs those experts with
the UNCHANGED single-rank binding (as a ``k == 1`` pseudo-batch), exchanges the fp32 rows by GATHER +
PLACE (never an add -- a rank-partitioned float sum is not the EP=1 association, and an additive
exchange over disjoint supports still carries the ``0.0 + -0.0 == +0.0`` signed-zero hazard), and then
every rank runs the SAME ``moe.combine`` over the same ``[T*k, H]`` fp32 buffer in ascending
global-expert-id order, with the shared expert joining at its declared position before the single
bf16 round.

Cases (each reported PASS/FAIL with max|delta| and the first diverging stage; nothing is loosened):
  (a) EP=2 (and EP=4 where the GPUs allow) logits + EVERY recorded stage bitwise == EP=1;
  (b) cross-rank: every rank of the group holds bitwise-identical replicated activations;
  (c) TP=2 x EP=2 (a mixed placement) bitwise == TP=1/EP=1;
  (d) TP=2/EP=1 -- the TP-only regression, so the EP install cannot have moved the TP path;
  plus, recorded not gated: trainer_fwd == trainer_score, a backward smoke through the EP exchange,
  and the held-expert-parameter count (EP is a memory partition, not only a load filter).

Placement naming: ``tp{T}ep{E}`` needs ``T*DP == E*ETP`` ranks (Megatron's identity, which
``Placement.__post_init__`` enforces): tp1ep2 is TP=1/DP=2/EP=2 on 2 ranks, tp2ep2 is TP=2/DP=1/EP=2 on
2 ranks, tp1ep4 is TP=1/DP=4/EP=4 on 4 ranks. Every rank is fed the SAME batch: EP here partitions the
expert WEIGHTS over ranks that share the activations (the precondition ``shard()``'s EP combine
documents), which is why "cross-rank identical" is a meaningful gate and not a tautology.

    source /mnt/local_store/isoexec-bringup/env.sh
    $PY examples/validation/gate_ep.py --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe \\
        --out /mnt/local_store/isoexec-results/ep --gpus 4,5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

PIK_LEAVES = 8
LEAF_DTYPE = "bf16"

# name -> (world, tp, ep). dp is derived: tp*dp == ep*etp with etp in {1, tp}; the gate only uses
# etp == 1 (whole experts per rank) and etp == tp is left to the ETP gate.
CONFIGS: dict[str, tuple[int, int, int]] = {
    "tp1ep1": (1, 1, 1),
    "tp2ep1": (2, 2, 1),
    "tp1ep2": (2, 1, 2),
    "tp2ep2": (2, 2, 2),
    "tp1ep4": (4, 1, 4),
    "tp1ep8": (8, 1, 8),
    # The candidate PRODUCTION shape: every rank shares the batch (TP replicates activations), so the
    # EP group is contained in a batch-sharing rank set -- the precondition this transport needs.
    # dp = world/tp = 1, so etp = tp*dp/ep = 1: experts split 8 ways and held whole.
    "tp4ep4": (4, 4, 4),
    "tp8ep8": (8, 8, 8),
    # THE ALIGNED PRODUCTION SHAPE (examples/isoexec/run_qwen35_dapo_isoexec.sh): TP=4, EP=8, ETP=1
    # on 8 GPUs, so dp = world/tp = 2 and the EP group spans BOTH DP replicas -- the ranks of the EP
    # group do NOT share a batch. Run twice: `tp4ep8` with the same batch on both replicas (so it can
    # be compared against tp1ep1 directly, and all 8 ranks must agree bitwise), and `tp4ep8dp` with a
    # DIFFERENT batch per DP replica, which is the real production semantics -- replica 0 is compared
    # against tp1ep1 and replica 1 against tp1ep1b, and only ranks within a TP group must agree.
    "tp4ep8": (8, 4, 8),
    "tp4ep8dp": (8, 4, 8),
    # world=1 baseline on the SECOND batch (the seeded synthetic one), the reference for replica 1.
    "tp1ep1b": (1, 1, 1),
}
BASELINE = "tp1ep1"
BASELINE_B = "tp1ep1b"
# Configs whose DP replicas are fed DIFFERENT batches (the production semantics).
DP_DISTINCT = frozenset({"tp4ep8dp"})
# The seed the synthetic "batch B" is drawn with; `tp1ep1b` and every dp_rank>0 replica use it.
SEED_A, SEED_B = "20260903", "20260904"


def _log(msg: str, tag: str = "") -> None:
    print(f"[gate-ep{(' ' + tag) if tag else ''}] {msg}", flush=True)


def axes(name: str) -> dict:
    world, tp, ep = CONFIGS[name]
    # dp closes Megatron's identity tp*dp == ep*etp at etp == 1 (or etp == tp when ep == 1).
    dp = world // tp
    return {"world": world, "tp": tp, "ep": ep, "dp": dp}


# ------------------------------------------------------------------------------------------------------
# driver
# ------------------------------------------------------------------------------------------------------


def run_workers(args, name: str, gpus: list[int]) -> list[dict]:
    from gate_tensor_parallel import _free_port

    a = axes(name)
    port = _free_port()
    out_c = os.path.join(args.out, name)
    os.makedirs(out_c, exist_ok=True)
    procs = []
    for r in range(a["world"]):
        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": str(gpus[r % len(gpus)]),
                "RANK": str(r),
                "WORLD_SIZE": str(a["world"]),
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
            }
        )
        log = open(os.path.join(out_c, f"worker_rank{r}.log"), "w")
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            "--config",
            name,
            "--rank",
            str(r),
            "--ckpt",
            args.ckpt,
            "--out",
            args.out,
            "--min-free-mib",
            str(args.min_free_mib),
            "--wait-s",
            str(args.wait_s),
            "--nccl-timeout-s",
            str(args.nccl_timeout_s),
        ]
        if args.no_fwd:
            cmd.append("--no-fwd")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for p, log in procs:
        try:
            codes.append(p.wait(timeout=args.worker_timeout_s))
        except subprocess.TimeoutExpired:
            p.kill()
            codes.append(-9)
        log.close()
    results = []
    for r in range(a["world"]):
        path = os.path.join(out_c, f"worker_rank{r}.json")
        if os.path.exists(path):
            results.append(json.load(open(path)))
        else:
            tail = open(os.path.join(out_c, f"worker_rank{r}.log")).read()[-4000:]
            results.append({"rank": r, "ok": False, "error": "no worker json", "log_tail": tail})
        results[r]["exit_code"] = codes[r]
    return results


def driver(args) -> int:
    from gate_tensor_parallel import compare_stage_traces, pick_gpus

    os.makedirs(args.out, exist_ok=True)
    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        _log(f"REFUSAL: unknown config(s) {unknown}; known: {sorted(CONFIGS)}")
        return 2
    first = [n for n in (BASELINE, BASELINE_B) if n in names]
    order = first + [n for n in names if n not in first]
    gpus = (
        [int(x) for x in args.gpus.split(",")]
        if args.gpus
        else pick_gpus(max(axes(n)["world"] for n in order), args.min_free_mib, args.wait_s)
    )
    need = max(axes(n)["world"] for n in order)
    if len(gpus) < need:
        _log(
            f"REFUSAL: {order} needs {need} GPUs (one rank per GPU: NCCL refuses two ranks on one device); have {gpus}"
        )
        return 2
    report: dict = {
        "ckpt": args.ckpt,
        "configs": order,
        "gpus": gpus,
        "pik_leaves": PIK_LEAVES,
        "leaf_dtype": LEAF_DTYPE,
        "workers": {},
        "results": {},
    }
    t0 = time.time()
    for name in order:
        a = axes(name)
        _log(f"== {name} (world={a['world']} tp={a['tp']} ep={a['ep']} dp={a['dp']}) on GPUs {gpus[: a['world']]}")
        res = run_workers(args, name, gpus[: a["world"]])
        report["workers"][name] = res
        _log(
            f"{name} workers ok={all(r.get('ok') for r in res)} "
            + "; ".join(f"r{r.get('rank')}: exit={r.get('exit_code')} {str(r.get('error', ''))[:200]}" for r in res)
        )

    def trace_dir(name: str, d: int) -> str:
        return os.path.join(args.out, name, f"dp{d}", "traces", "batchA_trainer_score")

    base_a = BASELINE if os.path.isdir(trace_dir(BASELINE, 0)) else None
    base_b = BASELINE_B if os.path.isdir(trace_dir(BASELINE_B, 0)) else None
    report["baseline"], report["baseline_b"] = base_a, base_b
    results = report["results"]
    rows: list[dict] = []
    for name in order:
        aa = axes(name)
        distinct = name in DP_DISTINCT
        for d in range(aa["world"] // aa["tp"]):
            mine = trace_dir(name, d)
            if not os.path.isdir(mine):
                continue
            ref_name = base_a if (not distinct or d == 0) else base_b
            row = {"config": name, "dp": d, "ref": ref_name}
            # BASELINE and BASELINE_B are the two world=1 references (different batches, so they are
            # not comparable to each other); every other row is compared against one of them.
            if ref_name is not None and name not in (BASELINE, BASELINE_B):
                c = compare_stage_traces(mine, trace_dir(ref_name, 0))
                bad = [r for r in c["table"] if r["status"] != "PASS"]
                row.update(
                    {
                        "match": c["match"],
                        "compared": c.get("compared"),
                        "first_divergence": c["first_divergence"],
                        "max_abs_diff": max((r.get("max_abs_diff", 0.0) for r in bad), default=0.0),
                        "first_red": bad[0] if bad else None,
                    }
                )
                results[f"{name}_dp{d}_vs_{ref_name}"] = c
                _log(
                    f"{name} dp{d} vs {ref_name}: match={c['match']} compared={c.get('compared')} "
                    f"first_divergence={c['first_divergence']!r}" + (f" first_red={bad[0]}" if bad else "")
                )
            else:
                row["match"] = None  # this IS a baseline
                row["ref"] = "-"
            rows.append(row)
    report["rows"] = rows
    for name in order:
        ws = report["workers"].get(name, [])
        r0 = next((w for w in ws if w.get("rank") == 0), None) or {}
        results[f"{name}_cross_rank_identical"] = r0.get("cross_rank")
        results[f"{name}_cross_group"] = r0.get("cross_group")
        results[f"{name}_fwd_vs_score"] = r0.get("fwd_vs_score")
        results[f"{name}_expert_params"] = {w.get("rank"): w.get("expert_params") for w in ws}
    verdict: dict[str, bool] = {}
    for r in rows:
        if r.get("match") is not None:
            verdict[f"{r['config']}_dp{r['dp']}_bitwise_vs_{r['ref']}"] = bool(r["match"])
    for name in order:
        if axes(name)["world"] > 1:
            cr = results.get(f"{name}_cross_rank_identical") or {}
            verdict[f"{name}_cross_rank_identical"] = bool(cr.get("match"))
    verdict["workers_ok"] = all(all(w.get("ok") for w in ws) for ws in report["workers"].values())
    report["verdict"] = verdict
    report["GATE"] = "PASS" if verdict and all(verdict.values()) else "FAIL"
    report["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    lines = [
        f"# EP gate: {report['GATE']}",
        "",
        f"ckpt `{args.ckpt}`; configs {order}; GPUs {gpus}; pik G={PIK_LEAVES} leaf={LEAF_DTYPE}; "
        f"wall {report['wall_s']}s",
        "",
        "| case | world/tp/ep/dp | dp replica | reference | bitwise | max abs diff | first divergence | "
        "cross-rank (group) | expert params/rank |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        name, aa = r["config"], axes(r["config"])
        cr = results.get(f"{name}_cross_rank_identical") or {}
        ep_par = results.get(f"{name}_expert_params") or {}
        fp = ep_par.get(0, ep_par.get("0"))
        lines.append(
            f"| {name} | {aa['world']}/{aa['tp']}/{aa['ep']}/{aa['dp']} | {r['dp']} | {r['ref']} | "
            + ("BASELINE" if r.get("match") is None else ("**PASS**" if r["match"] else "**FAIL**"))
            + f" | {r.get('max_abs_diff', 0.0)} | {r.get('first_divergence')!r} | "
            + (
                "n/a"
                if aa["world"] == 1
                else ("PASS" if cr.get("match") else f"FAIL {cr.get('bad', [])[:2]}")
                + f" ({results.get(f'{name}_cross_group')})"
            )
            + f" | {fp} |"
        )
    lines.append("")
    for k, v in verdict.items():
        lines.append(f"- {k}: **{'PASS' if v else 'FAIL'}**")
    for name in order:
        f = results.get(f"{name}_fwd_vs_score")
        if f:
            lines.append(
                f"- {name} trainer_fwd vs trainer_score: match={f.get('match')} backward={f.get('backward_smoke')}"
            )
    with open(os.path.join(args.out, "gate.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    _log(f"RESULT: {report['GATE']} {verdict}; wall {report['wall_s']}s; report {os.path.join(args.out, 'gate.json')}")
    return 0 if report["GATE"] == "PASS" else 1


# ------------------------------------------------------------------------------------------------------
# worker (one rank)
# ------------------------------------------------------------------------------------------------------


def worker(args) -> int:
    from isoexec.runtimes.eager.host import apply_trainer_env

    apply_trainer_env(args.ckpt)
    import torch
    import torch.distributed as dist
    from gpu_utils import wait_for_gpu
    from gate_tensor_parallel import _param_digests, traced_forward_tp

    a = axes(args.config)
    world, tp, ep, dp = a["world"], a["tp"], a["ep"], a["dp"]
    rank = args.rank
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    wait_for_gpu(args.min_free_mib, args.wait_s, log=_log)
    from datetime import timedelta

    # Always a real process group, world=1 included: the traced forward's cross-rank checks and the
    # vocab gather go through torch.distributed, and a 1-rank group makes them the identity instead of
    # a special case.
    # PER-COMMUNICATOR channels (M4): no process-wide NCCL pin, an eight-CTA ceiling on the TP
    # group, which carries pik's byte transport and no NCCL arithmetic. Declaring it is what makes
    # `nccl_identity.effective_identity()` say `per_communicator` -- the environment is identical to
    # `unpinned` and the contract's trainer entry names the former.
    from isoexec.ops.collectives.nccl_channels import (
        declare_and_options,
    )

    dist.init_process_group(
        "nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=world,
        device_id=dev,
        timeout=timedelta(seconds=args.nccl_timeout_s),
        pg_options=declare_and_options(tp=tp, ep=ep, dp=dp),
    )
    world_group = dist.group.WORLD
    # The rank grid: TP groups are CONTIGUOUS blocks of `tp` ranks (so rank = dp_rank*tp + tp_rank),
    # DP groups stride across them, and the EP group is the whole world whenever ep > 1 -- exactly
    # mcore's layout for TP=4 / EP=8 / DP=2 on 8 GPUs. shard() only READS these handles off the
    # Placement; it never creates a group, which is why the gate has to build them.
    if ep not in (1, world):
        raise SystemExit(f"gate_ep expresses ep in {{1, world}} only; got ep={ep} world={world}")
    if world % tp:
        raise SystemExit(f"world={world} is not a multiple of tp={tp}")
    tp_groups = [dist.new_group(list(range(g * tp, (g + 1) * tp))) for g in range(world // tp)]
    tp_rank, dp_rank = rank % tp, rank // tp
    tp_group = tp_groups[dp_rank]
    ep_group = world_group if ep == world and world > 1 else None
    ep_rank = rank if ep > 1 else 0
    # Which batch this rank sees. Replica 0 always replays the recorded oracle batch (so it can be
    # compared key-for-key against the M0 trace); under DP_DISTINCT the other replicas get a seeded
    # synthetic batch of the same shape, which is what makes "the EP group spans two token sets" real.
    distinct = args.config in DP_DISTINCT
    use_oracle = (not distinct) or dp_rank == 0
    # Without an oracle trace, non-distinct DP ranks must share the same
    # synthetic batch for the fallback comparison.
    os.environ["ISOEXEC_GATE_SEED"] = SEED_B if distinct and dp_rank > 0 else SEED_A
    if args.config == BASELINE_B:
        use_oracle, os.environ["ISOEXEC_GATE_SEED"] = False, SEED_B

    t0 = time.time()
    from isoexec import api
    from isoexec.models.qwen3_5_35b_a3b import import_hf
    from isoexec.ops.collectives.pik_tp_invariant import (
        _disable_pik_p2p,
    )
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.schema import Axis, Placement

    installs = install_trainer_kernels(args.ckpt)
    if world > 1:
        _disable_pik_p2p()  # NCCL moves the bytes; pik still owns the tree
    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    t, one = Axis(tp, tp_rank, tp_group if tp > 1 else None), Axis(1, 0, None)
    placement = Placement(
        tp=t,
        ep=Axis(ep, ep_rank, ep_group),
        dp=Axis(dp, dp_rank, None),
        pp=one,
        etp=t if ep == 1 else one,
        cp=one,
        side="trainer",
        leaves=PIK_LEAVES,
        leaf_dtype=LEAF_DTYPE,
    )
    out_c = os.path.join(args.out, args.config)
    res: dict = {
        "rank": rank,
        "config": args.config,
        "axes": a,
        "ok": False,
        "installs": {k: v for k, v in installs.items() if k != "env"},
    }
    weights = os.path.join(args.ckpt, "model.safetensors")
    if not os.path.exists(weights):
        weights = args.ckpt
    model = api.build(cfg, host="eager", placement=placement, checkpoint=weights, device=dev)
    res["shard_report"] = {k: v for k, v in model.shard_report.items() if k != "ignored_hf_keys"}
    res["bindings"] = model.ops.describe()
    res["params"] = sum(p.numel() for p in model.parameters())
    res["expert_params"] = sum(p.numel() for n, p in model.named_parameters() if ".mlp.experts." in n)
    res["alloc_mib_after_load"] = torch.cuda.memory_allocated() >> 20
    _log(
        f"sharded+loaded: {res['shard_report'].get('placement')} params={res['params']:,} "
        f"expert_params={res['expert_params']:,} alloc={res['alloc_mib_after_load']} MiB ({time.time() - t0:.1f}s)",
        f"{args.config} r{rank}",
    )
    # ``traced_forward_tp`` replays the recorded oracle batch when handed a trace dir that exists, and
    # a seeded synthetic batch of the same shape otherwise (ISOEXEC_GATE_SEED / _LENGTHS).
    trA = os.path.join(args.ckpt, "traces", "batchA_trainer_score") if use_oracle else os.path.join(out_c, "_nobatch")
    # One recorder per DP replica (its TP rank 0): replicas see different tokens under DP_DISTINCT, so
    # each needs its own trace to compare against its own world=1 baseline.
    recorder = tp_rank == 0
    myA = os.path.join(out_c, f"dp{dp_rank}", "traces", "batchA_trainer_score")
    # Replicated activations live inside a TP group; ranks in different DP replicas hold different
    # tokens under DP_DISTINCT, so world-wide identity is only claimed when every replica shares a batch.
    cross = world_group if not distinct else tp_group
    res["cross_group"] = "world" if not distinct else f"tp{tp}"
    infoA = traced_forward_tp(
        model,
        trA,
        myA if recorder else None,
        grad=False,
        mode="trainer_score",
        group=tp_group,
        rank=rank,
        cross_group=cross,
    )
    res["cross_rank"] = infoA["cross_rank"]
    _log(
        f"batch A trainer_score: wall {infoA['wall_s']}s cross-rank identical={infoA['cross_rank']['match']} "
        f"bad={infoA['cross_rank']['bad'][:3]}",
        f"{args.config} r{rank}",
    )
    if not args.no_fwd:
        myF = os.path.join(out_c, f"dp{dp_rank}", "traces", "batchA_trainer_fwd")
        infoF = traced_forward_tp(
            model,
            trA,
            myF if recorder else None,
            grad=True,
            mode="trainer_fwd",
            group=tp_group,
            rank=rank,
            cross_group=cross,
        )
        if recorder:
            from isoexec.debug.oracle_trace import (
                compare_traces,
                load_index,
            )

            fwd = compare_traces(myF, myA, keys=list(load_index(myF)["order"]), quiet=True)
            fwd["backward_smoke"] = infoF.get("backward")
            res["fwd_vs_score"] = fwd
            _log(
                f"trainer_fwd == trainer_score: {fwd['match']} first={fwd['first_divergence']!r}; "
                f"backward: {infoF.get('backward')}",
                f"{args.config} r{rank}",
            )
    if rank == 0:
        json.dump(_param_digests(model), open(os.path.join(out_c, "param_sha256_rank0.json"), "w"), indent=1)
    res["footprint_mib"] = {
        "torch_peak_allocated": torch.cuda.max_memory_allocated() >> 20,
        "torch_peak_reserved": torch.cuda.max_memory_reserved() >> 20,
    }
    res["wall_s"] = round(time.time() - t0, 1)
    res["ok"] = True
    json.dump(res, open(os.path.join(out_c, f"worker_rank{rank}.json"), "w"), indent=1, default=str)
    dist.barrier(group=world_group)
    dist.destroy_process_group()
    _log(f"done: peak {res['footprint_mib']} wall {res['wall_s']}s", f"{args.config} r{rank}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="tp1ep1,tp1ep1b,tp2ep1,tp1ep2,tp2ep2,tp1ep4,tp4ep4,tp1ep8,tp4ep8,tp4ep8dp")
    ap.add_argument("--gpus", default="", help="comma-separated GPU indices, one per rank (default: the freest)")
    ap.add_argument("--min-free-mib", type=int, default=5000)
    ap.add_argument("--wait-s", type=int, default=900)
    ap.add_argument("--worker-timeout-s", type=int, default=1500)
    ap.add_argument("--nccl-timeout-s", type=int, default=180)
    ap.add_argument("--no-fwd", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config", default=BASELINE)
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    if args.worker:
        try:
            return worker(args)
        except Exception as e:  # noqa: BLE001 -- a worker failure must be visible in its json, not only its log
            import traceback

            traceback.print_exc()
            out_c = os.path.join(args.out, args.config)
            os.makedirs(out_c, exist_ok=True)
            json.dump(
                {
                    "rank": args.rank,
                    "config": args.config,
                    "ok": False,
                    "error": f"{type(e).__name__}: {str(e)[:2000]}",
                },
                open(os.path.join(out_c, f"worker_rank{args.rank}.json"), "w"),
                indent=1,
            )
            return 1
    return driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
