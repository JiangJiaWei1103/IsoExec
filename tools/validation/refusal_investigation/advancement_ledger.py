"""Retain CPUAdam advancement evidence without changing training artifacts."""

import argparse
import datetime
import json
import math
import os
import re
import time
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_interval(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite interval")
    return number


def file_identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size]


def read_stable_json(path, before):
    contents = path.read_text()
    if file_identity(path.stat()) != file_identity(before):
        raise OSError("receipt changed while being read")
    return json.loads(contents)


def summarize(value, rank, update):
    errors, counts, counter_values = [], {}, []
    owned_rows = {}
    current_input_names = {
        key.split("/cpu-input-gradient/")[0] for key in value.get("hashes", {}) if "/cpu-input-gradient/" in key
    }
    if (value.get("rank"), value.get("update"), value.get("phase")) != (rank, update, "after-step"):
        errors.append("receipt identity disagrees with path")
    if not value.get("version"):
        errors.append("missing version")
    layout = value.get("layout")
    if not isinstance(layout, dict) or not layout:
        errors.append("missing or empty layout")
        layout = {}
    owned = 0
    unavailable = 0
    for name, row in layout.items():
        if not isinstance(row, dict) or row.get("status") not in ("owned", "not-owned"):
            errors.append(f"{name}: malformed ownership status")
            continue
        if row["status"] == "not-owned":
            continue
        owned += 1
        status = row.get("update_status", "missing")
        counts[status] = counts.get(status, 0) + 1
        has_step = "step" in row.get("state_keys", [])
        current_input = name in current_input_names
        owned_rows[name] = {
            "update_status": status,
            "step_state_present": has_step,
            "current_cpu_input_gradient_hash": current_input,
        }
        if status != "advanced":
            errors.append(f"{name}: {status}")
        if not has_step or not current_input:
            errors.append(f"{name}: missing CPUAdam step state or current input gradient hash")
        counter = row.get("state_values", {}).get("step")
        if counter is None:
            unavailable += 1  # Tensor-valued counters have hashes, not scalar values, in receipts.
        elif (
            not isinstance(counter, (int, float))
            or isinstance(counter, bool)
            or not math.isfinite(counter)
            or counter < 0
            or int(counter) != counter
        ):
            errors.append(f"{name}: invalid scalar Adam counter")
        else:
            counter_values.append(counter)
    if owned == 0:
        errors.append("no owned TP-replicated parameters in pinned CPUAdam receipt")
    if (
        value.get("verdict") != "clean"
        or value.get("error")
        or value.get("failures")
        or value.get("nonfinite")
        or any(value.get("persistence_errors", []))
    ):
        errors.append("unclean diagnostic receipt")
    return {
        "rank": rank,
        "update": update,
        "version": value.get("version"),
        "verdict": value.get("verdict"),
        "owned": owned,
        "owned_rows": owned_rows,
        "update_status_counts": counts,
        "scalar_counter_count": len(counter_values),
        "scalar_counter_min": min(counter_values, default=None),
        "scalar_counter_max": max(counter_values, default=None),
        "tensor_counter_values_unavailable": unavailable,
        "violation_count": len(errors),
        "violations": errors[:8],
    }


def poll(args):
    for name in ("ranks", "updates", "steps"):
        value = getattr(args, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    output = args.output.resolve()
    root = args.artifact_root.resolve()
    run = args.run.resolve()
    if any(output.is_relative_to(p) for p in (root, run, Path("/home/ray/default"))):
        raise ValueError("ledger must be outside runtime, artifacts, and workspace")
    old = json.loads(output.read_text()) if output.exists() else {}
    identity = {
        "artifact_root": str(root),
        "run": str(run),
        "expected_ranks": args.ranks,
        "expected_updates": args.updates,
        "expected_steps": args.steps,
    }
    if old and any(old.get(key) != value for key, value in identity.items()):
        raise ValueError("refusing to change run identity or expected coverage in an existing ledger")
    records = old.get("files", {})
    pending = {}
    for path in (root / ".trainer").glob("rank*-pid*/update*/after-step.json"):
        relative = str(path.relative_to(root))
        match = re.fullmatch(r"\.trainer/rank(\d+)-pid(\d+)/update(\d+)/after-step.json", relative)
        if not match:
            continue
        rank, pid, update = map(int, match.groups())
        try:
            stat = path.stat()
            source_identity = file_identity(stat)
            if records.get(relative, {}).get("source_identity") == source_identity:
                continue
            result = summarize(read_stable_json(path, stat), rank, update)
            prior = records.get(relative, {})
            result.update(
                pid=pid,
                source_identity=source_identity,
                observed_violation=bool(prior.get("observed_violation") or result["violation_count"]),
            )
            records[relative] = result
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            pending[relative] = type(exc).__name__
    grouped = {}
    for path, row in records.items():
        grouped.setdefault((row["update"], row["rank"]), []).append((path, row))
    gaps, violations = [], []
    for update in range(1, args.updates + 1):
        for rank in range(args.ranks):
            rows = grouped.get((update, rank), [])
            if not rows:
                gaps.append([update, rank])
            elif len(rows) != 1 or any(r["observed_violation"] or p in pending for p, r in rows):
                violations.append(
                    {"update": update, "rank": rank, "reason": "ambiguous, pending, or invalid advancement"}
                )
    versions = {}
    for row in records.values():
        versions.setdefault(row["update"], set()).add(row["version"])
        if not (1 <= row["update"] <= args.updates and 0 <= row["rank"] < args.ranks):
            violations.append({"update": row["update"], "rank": row["rank"], "reason": "unexpected identity"})
    for update, values in versions.items():
        if len(values) != 1:
            violations.append({"update": update, "reason": "ranks disagree on weight version"})
    log = (run / "run.log").read_text(errors="replace") if (run / "run.log").exists() else ""
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    norms = {}
    pieces = re.split(r"Step (\d+):\s*\n", log)
    for index in range(1, len(pieces), 2):
        matches = re.findall(r"['\"]policy/grad_norm['\"]:\s*['\"]?([^,'\"\s}]+)", pieces[index + 1])
        if matches:
            try:
                value = float(matches[-1])
                norms[pieces[index]] = {
                    "value": value if math.isfinite(value) else str(value),
                    "finite": math.isfinite(value),
                }
            except ValueError:
                norms[pieces[index]] = {"value": "malformed", "finite": False}
    grad_complete = all(norms.get(str(step), {}).get("finite") for step in range(1, args.steps + 1))
    terminal = None
    try:
        terminal = json.loads((run / "exit.json").read_text())
    except (OSError, ValueError):
        pass
    result = {
        "artifact_root": str(root),
        "run": str(run),
        "pid": os.getpid(),
        "polled_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "files": records,
        "pending": pending,
        "expected_updates": args.updates,
        "expected_ranks": args.ranks,
        "expected_steps": args.steps,
        "observed_rank_updates": len(grouped),
        "missing_rank_updates": gaps,
        "violations": violations,
        "grad_norm_by_training_step": norms,
        "finite_grad_norm_all_steps": grad_complete,
        "final_grad_norm": norms.get(str(args.steps)),
        "terminal": terminal,
        "advancement_complete": not gaps and not violations and not pending,
        "evidence_complete": not gaps and not violations and not pending and grad_complete,
        "scope": "Production HDO CPUAdam only. Owned TP-replicated parameters only; scalar counters may be unavailable; step grad_norm is mini-batch aggregate. A not-advanced row is unverified/possibly skipped, not proof of unchanged weights. This is not a run-success verdict; observer never stops production.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ranks", type=positive_int, default=8)
    parser.add_argument("--updates", type=positive_int, default=200)
    parser.add_argument("--steps", type=positive_int, default=50)
    parser.add_argument("--interval", type=positive_interval, default=12)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        result = poll(args)
        summary = {
            key: result[key]
            for key in ("observed_rank_updates", "violations", "advancement_complete", "evidence_complete")
        }
        if summary != previous:
            print(json.dumps(summary), flush=True)
            previous = summary
        if args.once or result["terminal"] is not None:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
