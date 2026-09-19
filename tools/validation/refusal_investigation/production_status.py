"""Read local production completion and refusal evidence; never modify run artifacts."""

import argparse
import ast
import json
import re
from pathlib import Path


def terminal_error(log, exited):
    """Select the terminal traceback, excluding config dumps and late startup warnings."""
    failures = list(re.finditer(r"Training failed at step (\d+) with ([^:\n]+):", log))
    if failures:
        failure = failures[-1]
        result = {"step": int(failure[1]), "training_exception": failure[2]}
        tail = log[failure.end() :]
    elif exited and exited.get("exit_code") not in (None, 0) and "Traceback (most recent call last):" in log:
        result = {"step": None, "training_exception": None}
        tail = log.rsplit("Traceback (most recent call last):", 1)[1]
    else:
        return None
    exception = re.compile(
        r"^((?:[A-Za-z_]\w*\.)*(?:[A-Za-z_]\w*Error|[A-Za-z_]\w*Exception|"
        r"Refusal|Exception|Error|SystemExit|KeyboardInterrupt)(?:\([^)]*\))?):\s*(.*)$"
    )
    for line in tail.splitlines():
        line = re.sub(r"^\([^)]*\bpid=\d+[^)]*\)\s*", "", line)
        match = exception.match(line)
        if match:
            # Only one exception line is retained; never include adjacent traceback/config lines.
            message = re.sub(r"https?://[^\s\"']+", "[URL omitted]", match[2])
            message = re.sub(
                r"(?i)\b((?:[\w-]*[_-])?(?:api[_-]?key|token|secret|password|authorization))"
                r"[\"']?\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
                r"\1=[REDACTED]",
                message,
            )
            message = re.sub(r"(?i)\bBearer\s+\S+|\b(?:wandb_v1_|sk-|hf_)[A-Za-z0-9_-]+", "[REDACTED]", message)
            result.update(exception=match[1], message=message[:800])
    return result


def status(run, *, target_steps=50, expected_ranks=8):
    run = run.resolve()
    path = run / "run.log"
    log = path.read_text(errors="replace") if path.exists() else ""
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    verdicts = {
        int(step): ast.literal_eval(values)
        for step, values in re.findall(r"IsoExec step (\d+) weight verdicts: (\[[^\n]+?\])", log)
    }
    exit_path = run / "exit.json"
    pending = []
    try:
        exited = json.loads(exit_path.read_text()) if exit_path.exists() else None
    except (OSError, ValueError) as exc:
        exited = None
        pending.append(f"exit.json: {type(exc).__name__}")
    stopped = re.findall(r"Reached max_training_steps=(\d+), stopping early", log)
    refusal_markers = (
        "requires exact-zero pre-update",
        "reshard-provenance:",
        "trainer-update:",
        "trainer-state-mismatch",
        "trainer-update-mismatch",
        "trainer-update-diagnostic-failure",
    )
    refusals = [line[:2000] for line in log.splitlines() if any(marker in line for marker in refusal_markers)]
    phases = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)[^\n]*?((?:Started|Finished): '[^']+')", log)
    result = {
        "run": str(run),
        "exit": exited,
        "engine_steps": sorted(verdicts),
        "unclean_engine_steps": {k: v for k, v in verdicts.items() if any(x != "clean" for x in v)},
        "engine_rank_counts": {k: len(v) for k, v in verdicts.items()},
        "explicit_completed_step_limit": int(stopped[-1]) if stopped else None,
        "training_done_logged": "Training done!" in log,
        "refusal_lines": refusals[-4:],
        "refusal_line_count": len(refusals),
        "phase": phases[-1] if phases else None,
        "pending_reads": pending,
        "terminal_error": terminal_error(log, exited),
    }
    urls = re.findall(r"https://wandb.ai/([^/\s]+)/([^/\s]+)/runs/([a-zA-Z0-9]+)", log)
    if urls:
        entity, project, run_id = urls[-1]
        result["wandb_url"] = f"https://wandb.ai/{entity}/{project}/runs/{run_id}"
    result["local_success"] = bool(
        exited
        and exited.get("exit_code") == 0
        and stopped
        and result["training_done_logged"]
        and not result["unclean_engine_steps"]
        and not result["terminal_error"]
        and not refusals
        and not pending
        and int(stopped[-1]) >= target_steps >= 50
        and set(verdicts) == set(range(1, int(stopped[-1]) + 1))
        and all(len(values) == expected_ranks for values in verdicts.values())
    )
    result["scope"] = "Local log evidence only; success also requires complete trainer/update receipts."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-steps", type=int, default=50)
    parser.add_argument("--expected-ranks", type=int, default=8)
    args = parser.parse_args()
    if args.target_steps < 50 or args.expected_ranks < 1:
        parser.error("target steps must be at least 50 and expected ranks positive")
    output = args.output.resolve()
    if output.is_relative_to(args.run.resolve()) or output.is_relative_to(Path("/home/ray/default")):
        parser.error("monitor output must be outside the run and workspace")
    result = status(args.run, target_steps=args.target_steps, expected_ranks=args.expected_ranks)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
