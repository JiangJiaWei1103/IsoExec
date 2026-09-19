"""Retain CPUAdam advancement evidence without changing training artifacts."""

import argparse
import ast
import datetime
import json
import math
import os
import re
import time
from pathlib import Path

TRAIN_RECORD = re.compile(
    r"^(?:\(skyrl_entrypoint pid=(?P<pid>\d+)\)\s+)?"
    r"(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)\s*\|\s*INFO\s*\|\s*"
    r"skyrl\.train\.trainer:train:\d+\s+-\s+(?P<message>.*)$"
)
PROGRESS = re.compile(
    r"^(?:\(skyrl_entrypoint pid=(?P<pid>\d+)\)\s+)?Training\s*Batches\s*Processed:\s*"
    r"\d+%\|.*\|\s*(?P<step>\d+)/(?P<total>\d+)\s+\[[^\r\n]*\]\s*$"
)


def metric_value(message):
    """Read one top-level norm without executing logged expressions or nested text."""
    try:
        node = ast.parse(message, mode="eval").body
        if not isinstance(node, ast.Dict):
            raise TypeError("metrics must be a dictionary")
        values = [
            value
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and key.value in ("grad_norm", "policy/grad_norm")
        ]
        if len(values) != 1:
            raise ValueError("expected exactly one top-level gradient norm")
        value = values[0]
        if isinstance(value, ast.Name) and value.id.lower() in (
            "nan",
            "inf",
            "infinity",
        ):
            number = float(value.id)
        elif (
            isinstance(value, ast.UnaryOp)
            and isinstance(value.op, (ast.USub, ast.UAdd))
            and isinstance(value.operand, ast.Name)
            and value.operand.id.lower() in ("nan", "inf", "infinity")
        ):
            number = float(value.operand.id) * (-1 if isinstance(value.op, ast.USub) else 1)
        else:
            literal = ast.literal_eval(value)
            if isinstance(literal, bool) or not isinstance(literal, (int, float, str)):
                raise ValueError("gradient norm is not numeric")
            number = float(literal)
        return {
            "value": number if math.isfinite(number) else str(number),
            "finite": math.isfinite(number),
        }
    except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
        return {"value": "malformed", "finite": False, "error": str(exc)}


def completed_grad_norms(log, expected_steps):
    """Pair trainer finish/status records with explicit completed progress, never ordinals."""
    log = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log)
    norms, errors, pending = {}, [], None
    completed, legacy = 0, False
    seen_finishes = set()
    partial_line = False
    for line_number, raw in enumerate(log.splitlines(keepends=True), 1):
        if not raw.endswith(("\n", "\r")):
            partial_line = True
            break  # A concurrent append may finish this record on the next poll.
        line = raw.rstrip("\r\n")
        record = TRAIN_RECORD.fullmatch(line)
        if record:
            legacy = False
            message, pid = record["message"], record["pid"]
            if re.fullmatch(r"Finished: ['\"]step['\"], time cost: [0-9.]+s", message):
                identity = (pid, record["timestamp"], message)
                sequence_errors = []
                if pending:
                    sequence_errors.append("prior finished step was not associated")
                    errors.append(
                        {
                            "line": line_number,
                            "reason": "new finish before prior step was associated",
                        }
                    )
                if identity in seen_finishes:
                    sequence_errors.append("duplicate finished-step record")
                    errors.append(
                        {
                            "line": line_number,
                            "reason": "duplicate finished-step record",
                        }
                    )
                seen_finishes.add(identity)
                pending = {
                    "pid": pid,
                    "finished_at": record["timestamp"],
                    "finish_line": line_number,
                    "metrics": [],
                    "errors": sequence_errors,
                }
                continue
            old = re.fullmatch(r"Step (\d+):\s*(.*)", message)
            if old:
                if pending is not None:
                    if pid != pending["pid"]:
                        pending["errors"].append("trainer PID changed between finish and legacy header")
                    if "declared_step" in pending:
                        pending["errors"].append("duplicate legacy step header")
                    pending["declared_step"] = int(old[1])
                    legacy = True
                message = old[2]
            if message.startswith("{"):
                if pending is None:
                    if re.search(r"['\"](?:policy/)?grad_norm['\"]\s*:", message):
                        errors.append(
                            {
                                "line": line_number,
                                "reason": "norm metrics without a preceding finished step",
                            }
                        )
                    continue
                if pid != pending["pid"]:
                    pending["errors"].append("trainer PID changed between finish and metrics")
                if record["timestamp"] < pending["finished_at"]:
                    pending["errors"].append("metrics timestamp precedes finished step")
                pending["metrics"].append(
                    metric_value(message) | {"metrics_line": line_number, "metrics_at": record["timestamp"]}
                )
            continue
        progress = PROGRESS.fullmatch(line)
        if progress:
            legacy = False
            if pending is None:
                continue  # Startup/refresh bars alone cannot establish completion.
            step, total = int(progress["step"]), int(progress["total"])
            if step == completed and not pending["metrics"]:
                continue  # Timer cleanup also prints Finished on a failed step.
            problem = None
            if total != expected_steps or not 1 <= step <= expected_steps:
                problem = "progress total or step is outside expected run coverage"
            elif step != completed + 1:
                problem = "duplicate, regressing, or skipped completed-step progress"
            if problem:
                errors.append({"line": line_number, "step": step, "reason": problem})
                if str(step) in norms:
                    norms[str(step)]["valid"] = False
                completed = max(completed, step)
                pending = None
                continue
            reasons = pending["errors"]
            if progress["pid"] is not None and progress["pid"] != pending["pid"]:
                reasons.append("progress PID disagrees with trainer records")
            if pending.get("declared_step", step) != step:
                reasons.append("legacy step header disagrees with progress")
            if len(pending["metrics"]) != 1:
                reasons.append("completed step requires exactly one metrics record")
            metric = pending["metrics"][0] if pending["metrics"] else {"value": "missing", "finite": False}
            if not metric["finite"]:
                reasons.append("completed gradient norm is malformed or nonfinite")
            norms[str(step)] = metric | {
                "valid": not reasons,
                "pid": pending["pid"],
                "finished_at": pending["finished_at"],
                "finish_line": pending["finish_line"],
                "progress_line": line_number,
                "format": "legacy-policy" if "declared_step" in pending else "trainer-status",
            }
            errors.extend({"line": line_number, "step": step, "reason": reason} for reason in reasons)
            completed, pending = step, None
            continue
        # Support the old field-only continuation only after a trusted trainer
        # Step header, not a bare Step string printed inside a generated response.
        if legacy and pending is not None and re.fullmatch(r"\s*['\"]policy/grad_norm['\"]\s*:.+", line):
            pending["metrics"].append(
                metric_value("{" + line.strip().rstrip(",") + "}") | {"metrics_line": line_number}
            )
        elif line.strip():
            legacy = False
    return (
        norms,
        errors,
        {
            "last_completed_progress": completed,
            "partial_trailing_line": partial_line,
            "unassociated_finish": None
            if pending is None
            else {key: value for key, value in pending.items() if key != "metrics"},
            "pending_metrics_count": len(pending["metrics"]) if pending else 0,
        },
    )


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
    norms, norm_errors, norm_pending = completed_grad_norms(log, args.steps)
    grad_complete = not norm_errors and all(
        norms.get(str(step), {}).get("finite") and norms[str(step)].get("valid")
        for step in range(1, args.steps + 1)
    )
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
        "grad_norm_parse_errors": norm_errors,
        "grad_norm_pending": norm_pending,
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
