"""Log a core_model gate result to Weights & Biases.

Every gate already writes a structured `gate.json`; this turns one into a wandb run so a verification
result is visible next to the training runs instead of living in a log file on one node. Importable
(the gates call `log_gate` when `--wandb` is passed) and runnable standalone against a `gate.json`
that has already been produced:

    export WANDB_API_KEY=...          # never written to disk by this module
    $PY examples/validation/wandb_gate.py \
        --gate-json /mnt/local_store/isoexec-results/m4_35b/gate.json \
        --name core_model-gate-tensor-parallel-35b --project qwen3.5-35b-dapo

What it logs: the verdict per check (1.0 pass / 0.0 fail, so the run's panels are readable), the
worst absolute difference and first diverging stage of every comparison, wall time, and the run's
configuration (checkpoint, topologies, leaf plan). A gate that FAILED logs as a failed gate -- the
point of putting it here is that a red result is as visible as a green one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

#: The project training runs live in, so a gate sits beside the run it certifies.
DEFAULT_PROJECT = "qwen3.5-35b-dapo"


def _flatten_comparisons(report: dict) -> dict:
    """`results` -> flat metrics: per comparison, the count checked and the worst |delta| seen."""
    out: dict = {}
    for key, val in (report.get("results") or {}).items():
        if not isinstance(val, dict):
            continue
        table = val.get("table") or val.get("rows") or []
        if isinstance(val.get("match"), bool):
            out[f"check/{key}"] = 1.0 if val["match"] else 0.0
        if table:
            out[f"compared/{key}"] = float(val.get("compared", len(table)))
            worst = 0.0
            for row in table:
                d = row.get("max_abs_diff") if isinstance(row, dict) else None
                if isinstance(d, (int, float)):
                    worst = max(worst, float(d))
            out[f"max_abs_diff/{key}"] = worst
        fd = val.get("first_divergence")
        if fd:
            out[f"first_divergence/{key}"] = str(fd)
    return out


def log_gate(
    report: dict,
    *,
    name: str,
    project: str = DEFAULT_PROJECT,
    job_type: str = "gate",
    notes: str = "",
    extra_config: dict | None = None,
):
    """Push one gate report to wandb. Returns the run URL, or None when wandb is unavailable.

    Never raises into a gate: a verification result that ran is worth more than the telemetry about
    it, so a logging failure is reported and swallowed.
    """
    if not os.environ.get("WANDB_API_KEY"):
        print("[wandb-gate] WANDB_API_KEY not set; skipping", flush=True)
        return None
    try:
        import wandb
    except Exception as e:  # noqa: BLE001
        print(f"[wandb-gate] wandb unavailable ({e}); skipping", flush=True)
        return None

    verdict = report.get("verdict") or {}
    gate = report.get("GATE") or ("PASS" if verdict and all(verdict.values()) else "UNKNOWN")
    config = {
        "ckpt": report.get("ckpt"),
        "gate": os.path.basename(name),
        "tps": report.get("tps"),
        "baseline_tp": report.get("baseline_tp"),
        "pik_leaves": report.get("pik_leaves"),
        "leaf_dtype": report.get("leaf_dtype"),
        **(extra_config or {}),
    }
    try:
        run = wandb.init(project=project, name=name, job_type=job_type, notes=notes, config=config)
    except Exception as e:  # noqa: BLE001
        print(f"[wandb-gate] wandb.init failed ({e}); skipping", flush=True)
        return None
    summary = {"gate/result": gate, "gate/passed": 1.0 if gate == "PASS" else 0.0}
    for k, v in verdict.items():
        summary[f"verdict/{k}"] = 1.0 if v else 0.0
    summary.update(_flatten_comparisons(report))
    if report.get("wall_s") is not None:
        summary["gate/wall_s"] = report["wall_s"]
    for tp, workers in (report.get("workers") or {}).items():
        if isinstance(workers, list):
            summary[f"workers/{tp}_ok"] = 1.0 if all(w.get("ok") for w in workers) else 0.0
            r0 = next((w for w in workers if w.get("rank") == 0), None)
            if r0 and isinstance(r0.get("shard_report"), dict):
                for f in ("loaded", "ep_filtered"):
                    if f in r0["shard_report"]:
                        summary[f"shard/{tp}_{f}"] = r0["shard_report"][f]
    for k, v in summary.items():
        run.summary[k] = v
    url = run.url
    run.finish()
    print(f"[wandb-gate] logged {name} ({gate}) -> {url}", flush=True)
    return url


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-json", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--job-type", default="gate")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    with open(args.gate_json) as fh:
        report = json.load(fh)
    url = log_gate(report, name=args.name, project=args.project, job_type=args.job_type, notes=args.notes)
    return 0 if url else 1


if __name__ == "__main__":
    raise SystemExit(main())
