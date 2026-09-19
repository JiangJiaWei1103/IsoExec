"""Retain compact read-only production evidence every 10–15 seconds."""

import argparse
import datetime
import json
import time
from pathlib import Path

from production_status import status
from trainer_verdict_monitor import poll


def clean_through(values):
    values = set(values)
    step = 0
    while step + 1 in values:
        step += 1
    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Separate monitor output directory")
    parser.add_argument("--interval", type=float, default=12)
    parser.add_argument("--expected-ranks", type=int, default=8)
    parser.add_argument("--target-steps", type=int, default=50)
    parser.add_argument("--updates-per-step", type=int, default=4)
    args = parser.parse_args()
    if not 10 <= args.interval <= 15 or args.expected_ranks < 1 or args.target_steps < 50 or args.updates_per_step < 1:
        parser.error("interval must be 10–15 seconds, target >=50, ranks and updates-per-step positive")
    run, root, output = args.run.resolve(), args.artifact_root.resolve(), args.output.resolve()
    if any(output.is_relative_to(path) for path in (run, root, Path("/home/ray/default"))):
        parser.error("monitor output must be outside the run, artifacts and workspace")
    output.mkdir(parents=True, exist_ok=True)
    trainer_output = output / "trainer-verdicts.json"
    while True:
        started = time.monotonic()
        try:
            trainer = poll(
                root,
                trainer_output,
                expected_ranks=args.expected_ranks,
                target_steps=args.target_steps,
                run_path=str(run),
            )
            current = status(run, target_steps=args.target_steps, expected_ranks=args.expected_ranks)
            clean_engine = [
                n
                for n in current["engine_steps"]
                if n not in current["unclean_engine_steps"] and current["engine_rank_counts"][n] == args.expected_ranks
            ]
            expected_updates = args.updates_per_step * (current["explicit_completed_step_limit"] or args.target_steps)
            missing_updates = sorted(set(range(1, expected_updates + 1)) - set(trainer["complete_clean_updates"]))
            summary = {
                "time": datetime.datetime.now(datetime.UTC).isoformat(),
                "run": str(run),
                "artifact_root": str(root),
                "phase": current["phase"],
                "engine_clean_through": clean_through(clean_engine),
                "trainer_clean_through": clean_through(trainer["complete_clean_trainer_steps"]),
                "optimizer_updates_clean_through": clean_through(trainer["complete_clean_updates"]),
                "expected_updates_through_target": expected_updates,
                "missing_or_unclean_target_updates": missing_updates,
                "engine_faults": current["unclean_engine_steps"],
                "trainer_faults": trainer["observed_faults"],
                "refusals": current["refusal_lines"],
                "exit": current["exit"],
                "terminal_error": current["terminal_error"],
                "trainer_pending_reads": trainer["pending_reads_retry_next_poll"],
                "success": bool(
                    current["local_success"]
                    and trainer["trainer_diagnostics_complete_through_target"]
                    and not missing_updates
                ),
            }
            temporary = output / "status.tmp"
            temporary.write_text(json.dumps({"summary": summary, "production": current}, indent=2) + "\n")
            temporary.replace(output / "status.json")
            with (output / "history.jsonl").open("a") as history:
                history.write(json.dumps(summary) + "\n")
            print(json.dumps(summary), flush=True)
            if current["exit"] is not None:
                return
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(
                json.dumps(
                    {
                        "time": datetime.datetime.now(datetime.UTC).isoformat(),
                        "monitor_error": f"{type(exc).__name__}: {exc}",
                    }
                ),
                flush=True,
            )
        time.sleep(max(1, args.interval - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
