"""Run EVERY core-component gate and print one verdict table.

This is the pre-production validation: nothing here is new evidence, it is the existing gates run
together, on this tree, in one place, so "everything passes" is a thing you can read rather than a
claim you have to trust. Each task owns its own GPU lane; tasks are packed onto free GPUs up to the
number of visible devices.

    source /mnt/local_store/isoexec-bringup/env.sh
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $PY examples/validation/validate_all.py \
        --out /mnt/local_store/isoexec-results/validate --tiers cpu,gate,endurance

Tiers
  cpu        the whole isoexec pytest suite (CPU)
  gate       eager-vs-oracle, shard()/TP, vLLM engine, Megatron host, FSDP2 -- each bitwise
  endurance  the RL loop (rollout vs trainer logprob diff must be exactly 0)
  big        the 35B-A3B topology gate (8 GPUs, ~35 min) -- off by default, add it explicitly

A task that fails is reported with its log path; the driver never re-runs to get a greener answer.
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
ORACLE = "/mnt/local_store/isoexec-fixtures"


def _log(m: str) -> None:
    print(f"[validate] {m}", flush=True)


def task(name, tier, gpus, argv, *, verdict_json=None, verdict_key="GATE", timeout=3600, env=None):
    return {
        "name": name,
        "tier": tier,
        "gpus": gpus,
        "argv": argv,
        "verdict_json": verdict_json,
        "verdict_key": verdict_key,
        "timeout": timeout,
        "env": env or {},
    }


def build_tasks(out: str, py: str, tiers: set[str], *, fixtures: str = ORACLE, model_35b: str | None = None) -> list[dict]:
    tiny_moe = os.path.join(fixtures, "tiny_qwen35_moe")
    tiny_dense = os.path.join(fixtures, "tiny_qwen35_dense")
    nineb = os.path.join(fixtures, "qwen35_9b")
    if "big" in tiers and not model_35b:
        raise ValueError("the big tier requires --model-35b")
    t: list[dict] = []
    g = lambda n: os.path.join(out, n)  # noqa: E731

    if "cpu" in tiers:
        t.append(
            task(
                "cpu_suite",
                "cpu",
                0,
                [
                    py,
                    "-m",
                    "pytest",
                    "isoexec/",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                ],
                timeout=2400,
                env={
                    "UV_CACHE_DIR": "/mnt/local_store/uv-cache",
                    "HF_HOME": "/mnt/local_store/hf",
                    "ISOEXEC_PY": py,
                    "CUDA_VISIBLE_DEVICES": "",
                },
            )
        )
    if "gate" in tiers:
        for nm, ck in (("eager_tiny_moe", tiny_moe), ("eager_tiny_dense", tiny_dense)):
            t.append(
                task(
                    nm,
                    "gate",
                    1,
                    [py, f"{HERE}/gate_eager_oracle.py", "--ckpt", ck, "--out", g(nm)],
                    verdict_json=f"{g(nm)}/gate.json",
                )
            )
        t.append(
            task(
                "eager_qwen35_9b",
                "gate",
                1,
                [py, f"{HERE}/gate_eager_oracle.py", "--ckpt", nineb, "--out", g("eager_qwen35_9b"), "--no-fwd"],
                verdict_json=f"{g('eager_qwen35_9b')}/gate.json",
                timeout=1800,
            )
        )
        t.append(
            task(
                "vllm_tiny_moe",
                "gate",
                1,
                [py, f"{HERE}/gate_vllm_engine.py", "--ckpt", tiny_moe, "--out", g("vllm_tiny_moe")],
                verdict_json=f"{g('vllm_tiny_moe')}/gate.json",
            )
        )
        t.append(
            task(
                "vllm_qwen35_9b",
                "gate",
                1,
                [
                    py,
                    f"{HERE}/gate_vllm_engine.py",
                    "--ckpt",
                    nineb,
                    "--out",
                    g("vllm_qwen35_9b"),
                    "--gpu-memory-utilization",
                    "0.35",
                    "--kv-cache-memory-mib",
                    "1024",
                ],
                verdict_json=f"{g('vllm_qwen35_9b')}/gate.json",
                timeout=2400,
            )
        )
        for nm, ck, tr in (
            ("megatron_tiny_moe", tiny_moe, g("eager_tiny_moe")),
            ("megatron_tiny_dense", tiny_dense, g("eager_tiny_dense")),
        ):
            t.append(
                task(
                    nm,
                    "gate",
                    1,
                    [py, f"{HERE}/gate_megatron.py", "--ckpt", ck, "--out", g(nm), "--m2-traces", tr],
                    verdict_json=f"{g(nm)}/gate.json",
                )
            )
        t.append(
            task(
                "tensor_parallel_tp124",
                "gate",
                4,
                [py, f"{HERE}/gate_tensor_parallel.py", "--ckpt", tiny_moe, "--out", g("tensor_parallel_tp124"), "--tps", "1,2,4"],
                verdict_json=f"{g('tensor_parallel_tp124')}/gate.json",
                timeout=2400,
            )
        )
        t.append(
            task(
                "fsdp2_dp12",
                "gate",
                2,
                [py, f"{HERE}/gate_fsdp2.py", "--ckpt", tiny_moe, "--out", g("fsdp2_dp12")],
                verdict_json=f"{g('fsdp2_dp12')}/gate.json",
                timeout=2400,
            )
        )
    if "endurance" in tiers:
        t.append(
            task(
                "endurance_tiny_moe",
                "endurance",
                1,
                [py, f"{HERE}/endurance.py", "--ckpt", tiny_moe, "--out", g("endurance_tiny_moe"), "--steps", "5"],
                verdict_json=f"{g('endurance_tiny_moe')}/endurance.json",
                verdict_key="RESULT",
                timeout=1800,
            )
        )
        t.append(
            task(
                "endurance_qwen35_9b",
                "endurance",
                1,
                [
                    py,
                    f"{HERE}/endurance.py",
                    "--ckpt",
                    nineb,
                    "--out",
                    g("endurance_qwen35_9b"),
                    "--steps",
                    "5",
                    "--optimizer",
                    "sgd",
                    "--lr",
                    "1e-7",
                    "--prompts",
                    "4",
                    "--prompt-len",
                    "32",
                    "--max-tokens",
                    "16",
                    "--gpu-memory-utilization",
                    "0.15",
                    "--kv-cache-memory-mib",
                    "1024",
                    "--max-model-len",
                    "128",
                ],
                verdict_json=f"{g('endurance_qwen35_9b')}/endurance.json",
                verdict_key="RESULT",
                timeout=3000,
            )
        )
    if "big" in tiers:
        t.append(
            task(
                "tensor_parallel_35b_tp48",
                "big",
                8,
                [
                    py,
                    f"{HERE}/gate_tensor_parallel.py",
                    "--ckpt",
                    model_35b,
                    "--out",
                    g("tensor_parallel_35b_tp48"),
                    "--tps",
                    "4,8",
                    "--min-free-mib",
                    "20000",
                    "--worker-timeout-s",
                    "3000",
                    "--no-fwd",
                ],
                verdict_json=f"{g('tensor_parallel_35b_tp48')}/gate.json",
                timeout=3600,
            )
        )
    return t


def verdict_of(t: dict, proc_rc: int) -> tuple[str, str]:
    """Require a successful exit before accepting the task report."""
    if proc_rc != 0:
        return ("FAIL", f"exit={proc_rc}; see the task log")
    p = t.get("verdict_json")
    if p and os.path.isfile(p):
        try:
            with open(p) as fh:
                rep = json.load(fh)
        except Exception as e:  # noqa: BLE001
            return ("ERROR", f"unreadable report: {e}")
        v = rep.get(t["verdict_key"])
        if isinstance(v, str):
            detail = ""
            if isinstance(rep.get("verdict"), dict):
                bad = [k for k, ok in rep["verdict"].items() if not ok]
                detail = ("failed: " + ", ".join(bad)) if bad else ""
            if t["verdict_key"] == "RESULT" and rep.get("steps"):
                worst = max(s.get("max_abs_diff", 0.0) for s in rep["steps"])
                detail = f"{len(rep['steps'])} steps, max|d|={worst:g}"
            return (v.split()[0], detail)
    return ("PASS" if proc_rc == 0 else "FAIL", f"exit={proc_rc} (no report file)")


def cpu_verdict(log_path: str, rc: int) -> tuple[str, str]:
    """Require a successful pytest exit and no reported failures."""
    try:
        with open(log_path) as fh:
            text = fh.read()
    except OSError as e:
        return ("ERROR", str(e))
    if "error" in text.lower() and "during collection" in text:
        return ("ERROR", "collection errors -- the suite never ran; see the log")
    failed = [ln.split("FAILED ")[1].strip() for ln in text.splitlines() if ln.startswith("FAILED ")]
    if rc != 0 and not failed:
        return ("ERROR", f"pytest exit={rc} with no FAILED lines; see the log")
    tail = [ln for ln in text.splitlines() if " passed" in ln and ("failed" in ln or "warning" in ln)]
    counts = tail[-1].strip() if tail else f"exit={rc}"
    if failed or rc != 0:
        return ("FAIL", f"{counts}; failures: {failed[:3]}")
    return ("PASS", counts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", default="cpu,gate,endurance")
    ap.add_argument("--py", default=os.environ.get("PY", sys.executable))
    ap.add_argument("--max-parallel", type=int, default=0, help="0 = as many as the GPU lanes allow")
    ap.add_argument("--wandb", action="store_true", help="log the summary to wandb")
    ap.add_argument("--wandb-name", default="isoexec-validation")
    ap.add_argument("--fixtures", default=ORACLE, help="root containing the oracle checkpoints")
    ap.add_argument("--model-35b", help="35B checkpoint required for the big tier")
    args = ap.parse_args()
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    visible = [x for x in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if x != ""]
    lanes = [int(x) for x in visible] if visible else list(range(8))
    tiers = {x.strip() for x in args.tiers.split(",") if x.strip()}
    tasks = build_tasks(args.out, args.py, tiers, fixtures=args.fixtures, model_35b=args.model_35b)
    _log(f"{len(tasks)} task(s) over {len(lanes)} GPU lane(s): {[t['name'] for t in tasks]}")

    free = list(lanes)
    running: list[tuple[dict, subprocess.Popen, list[int], str, float]] = []
    pending = list(tasks)
    results: dict[str, dict] = {}
    t0 = time.time()

    def launch(t: dict) -> bool:
        need = t["gpus"]
        if need > len(free):
            return False
        mine = [free.pop(0) for _ in range(need)]
        env = dict(os.environ)
        env.update(t["env"])
        if need:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in mine)
        log_path = os.path.join(args.out, f"{t['name']}.log")
        fh = open(log_path, "w")
        p = subprocess.Popen(t["argv"], cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
        running.append((t, p, mine, log_path, time.time()))
        _log(f"start {t['name']} on GPU {mine or '-'} -> {log_path}")
        return True

    while pending or running:
        progressed = False
        for t in list(pending):
            if args.max_parallel and len(running) >= args.max_parallel:
                break
            if launch(t):
                pending.remove(t)
                progressed = True
        for entry in list(running):
            t, p, mine, log_path, started = entry
            rc = p.poll()
            if rc is None:
                if time.time() - started > t["timeout"]:
                    p.kill()
                    rc = -9
                else:
                    continue
            running.remove(entry)
            free.extend(mine)
            wall = round(time.time() - started, 1)
            verdict, detail = cpu_verdict(log_path, rc) if t["name"] == "cpu_suite" else verdict_of(t, rc)
            results[t["name"]] = {
                "tier": t["tier"],
                "verdict": verdict,
                "detail": detail,
                "wall_s": wall,
                "log": log_path,
                "rc": rc,
            }
            _log(f"done  {t['name']}: {verdict} ({detail}) [{wall}s]")
            progressed = True
        if not progressed:
            time.sleep(5)

    ok = all(r["verdict"] == "PASS" for r in results.values())
    report = {
        "RESULT": "PASS" if ok else "FAIL",
        "tiers": sorted(tiers),
        "wall_s": round(time.time() - t0, 1),
        "tasks": results,
    }
    with open(os.path.join(args.out, "validate.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    width = max(len(k) for k in results) if results else 10
    lines = [
        f"# Core-component validation: {report['RESULT']}",
        "",
        "| component | tier | verdict | detail | s |",
        "|---|---|---|---|---|",
    ]
    print("\n" + "=" * 100)
    for name in sorted(results, key=lambda n: (results[n]["tier"], n)):
        r = results[name]
        print(f"  {r['verdict']:5s}  {name:{width}s}  {r['tier']:9s} {r['detail'][:70]}")
        lines.append(f"| `{name}` | {r['tier']} | **{r['verdict']}** | {r['detail']} | {r['wall_s']} |")
    print("=" * 100)
    _log(f"RESULT: {report['RESULT']} in {report['wall_s']}s")
    with open(os.path.join(args.out, "validate.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if args.wandb:
        sys.path.insert(0, HERE)
        from wandb_gate import log_gate

        flat = {
            "GATE": report["RESULT"],
            "verdict": {k: (v["verdict"] == "PASS") for k, v in results.items()},
            "wall_s": report["wall_s"],
        }
        log_gate(flat, name=args.wandb_name, job_type="validation", notes="All core core_model components, one run.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
