#!/usr/bin/env python3
"""Refresh a matched-step DAPO comparison from native W&B histories."""

import argparse
import json
import math
import re
import statistics
import time
from pathlib import Path

METRICS = [
    "reward/avg_raw_reward",
    "policy/grad_norm",
    "policy/policy_lr",
    "policy/rollout_train_logprobs_abs_diff_mean",
    "policy/rollout_train_logprobs_abs_diff_max",
    "generate/avg_num_tokens",
    "derived/generated_tokens_per_second",
    "trainer/tokens_per_second_per_gpu",
    "timing/generate",
    "timing/fwd_logprobs_values_reward",
    "timing/policy_train",
    "timing/sync_weights",
    "timing/step",
]
BASELINES = {
    "v41r30908": "September 8 predecessor",
    "jo6lw4wt": "September 1 bridge",
    "dpkax8ti": "August native reference",
}


def by_step(rows):
    steps = {
        int(r["trainer/global_step"]): r
        for r in rows
        if r.get("trainer/global_step") is not None and "timing/step" in r
    }
    for step, row in steps.items():
        tokens, seconds = row.get("generate/avg_num_tokens"), row.get("timing/generate")
        if isinstance(tokens, (int, float)) and isinstance(seconds, (int, float)) and seconds > 0:
            # These production comparisons all use 128 prompts with 16 responses each.
            steps[step] = {**row, "derived/generated_tokens_per_second": tokens * 128 * 16 / seconds}
    return steps


def refresh(root, run_dir):
    import wandb

    log = run_dir / "run.log"
    urls = re.findall(
        r"https://wandb.ai/[^\s]+/runs/[A-Za-z0-9]+", log.read_text(errors="replace") if log.exists() else ""
    )
    if not urls:
        return False
    url = urls[-1]
    path = url.split("wandb.ai/", 1)[1].replace("/runs/", "/")
    run = wandb.Api(timeout=60).run(path)
    rows = list(run.scan_history(page_size=500))
    (run_dir / "history.json").write_text(json.dumps(rows, indent=2, default=str))
    current = by_step(rows)
    cfg = json.loads((run_dir / "config.json").read_text())
    expected = cfg["trainer"]["max_training_steps"]
    if any(
        not math.isfinite(r["policy/grad_norm"])
        or r["policy/grad_norm"] <= 0
        or r["policy/rollout_train_logprobs_abs_diff_max"] != 0
        for r in current.values()
    ):
        raise RuntimeError("Current run has nonfinite/zero gradients or unequal pre-update scores")
    results = {}
    lines = [
        "# Qwen3.5-35B-A3B production DAPO comparison",
        "",
        f"Current run: [{run.id}]({url}). Completed training iterations: {len(current)}/{expected}.",
        "",
        (
            "Workload: 128 prompts × 16 samples, prompt limit 2,048, response limit 8,192, "
            "mini-batch 32 prompts. Each global iteration contains four optimizer mini-batches. "
            "Megatron TP4/EP8, vLLM TP8, CPU Adam, eight H100 80GB GPUs."
        ),
        "",
        (
            "Comparisons use only overlapping global step IDs. Changes in prompts, sampled lengths, "
            "software and hardware behavior can affect speed and reward; these are observations, "
            "not controlled causal estimates. Early steps are inside the 40-step learning-rate warmup. "
            "Pre-update score equality is distinct from expected score drift after optimizer updates."
        ),
        "",
        "Run status covers completion and numerical checks only; it does not certify historical performance parity.",
        "",
    ]
    for rid, label in BASELINES.items():
        historical = by_step(json.loads((root / f"history-{rid}.json").read_text()))
        common = sorted(set(current) & set(historical))
        metrics = {}
        for key in METRICS:
            metric_steps = [
                s
                for s in common
                if isinstance(current[s].get(key), (int, float)) and isinstance(historical[s].get(key), (int, float))
            ]
            pairs = [(current[s][key], historical[s][key]) for s in metric_steps]
            if pairs:
                now = statistics.mean(v[0] for v in pairs)
                old = statistics.mean(v[1] for v in pairs)
                metrics[key] = {
                    "current_mean": now,
                    "baseline_mean": old,
                    "ratio": now / old if old else None,
                    "steps": metric_steps,
                }
        results[rid] = {"label": label, "common_steps": common, "metrics": metrics}
        lines += [
            f"## {label}",
            "",
            f"[Historical run](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/{rid}); overlapping steps: {common}.",
            "",
            "| Metric | Current mean | Earlier mean | Difference | Current / earlier |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for k, v in metrics.items():
            ratio = f"{v['ratio']:.3f}" if v["ratio"] is not None and k != "reward/avg_raw_reward" else "—"
            delta = v["current_mean"] - v["baseline_mean"]
            lines.append(f"| {k} | {v['current_mean']:.6g} | {v['baseline_mean']:.6g} | {delta:+.6g} | {ratio} |")
        lines.append("")
    done = (run_dir / "exit.json").exists()
    exit_code = json.loads((run_dir / "exit.json").read_text())["exit_code"] if done else None
    passed = done and exit_code == 0 and bool(current) and (
        expected is None or sorted(current) == list(range(1, expected + 1))
    )
    receipt = {
        "status": "PASS" if passed else ("FAILED" if done else "RUNNING"),
        "status_scope": "completion_and_numerical_checks_only",
        "url": url,
        "completed_global_steps": sorted(current),
        "requested_global_steps": expected,
        "exit_code": exit_code,
        "comparisons": results,
    }
    (run_dir / "comparison.json").write_text(json.dumps(receipt, indent=2))
    (run_dir / "comparison.md").write_text("\n".join(lines))
    if current:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(12, 7))
            axes = axes.ravel()
            histories = {
                "Current standalone": current,
                **{
                    name: by_step(json.loads((root / f"history-{rid}.json").read_text()))
                    for rid, name in BASELINES.items()
                },
            }
            for ax, key, title in zip(
                axes,
                ["timing/step", "derived/generated_tokens_per_second", "reward/avg_raw_reward", "policy/grad_norm"],
                ["Iteration time (s)", "Generated output tokens / second", "Mean training reward", "Gradient norm"],
            ):
                for name, hist in histories.items():
                    points = [
                        (s, r[key])
                        for s, r in sorted(hist.items())
                        if s <= (expected or max(current)) and isinstance(r.get(key), (int, float))
                    ]
                    if points:
                        ax.plot(*zip(*points), marker="o", label=name)
                ax.set(xlabel="Global training iteration", title=title)
                ax.grid(alpha=0.2)
            axes[0].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(run_dir / "comparison.png", dpi=160)
            plt.close(fig)
        except ImportError:
            pass
    print(f"{receipt['status']} {len(current)}/{expected} {url}", flush=True)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    while True:
        try:
            done = refresh(a.root, a.run_dir)
        except Exception as exc:
            if not a.watch:
                raise
            print(f"Comparison refresh failed: {type(exc).__name__}: {exc}", flush=True)
            done = False
        if done or not a.watch:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
