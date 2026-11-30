#!/usr/bin/env python3
"""Verdict of one gate attempt of the IsoExec arm, from the receipts the IsoExec slime actor wrote (standard library).

The checks follow tools/validation/modal_slime_gate.py verify() in the IsoExec repository, for this gate's shape:
rollout 0 trains --optimizer-steps steps from W0, every later rollout only compares at the updated weights, and a
weight sync precedes every rollout and follows the last one. Added here: reference_rollout0.json (the reference pass
equals the actor pass before the first update, IsoExec 6b1a6b74) and the sampled tokens' log-probabilities: the
engines report them from the logprob recipe the trainer scores with, so sampled_logprob_rollout<N>.json must show
0 different elements for every rollout and every train/rollout_train_logprobs_abs_diff_max slime logged must be 0.

Without --fault the attempt passes when the entry exited 0 and every receipt is present and consistent. With --fault
it is a negative check: it passes when the entry FAILED and its log holds that fault's refusal.

Exit 0 pass, 5 fail. --out receives the verdict as JSON; the comparison counts of every receipt are copied into it,
and so is every train/rollout_train_logprobs_abs_diff_* value slime logged (the sampled tokens' log-prob gap between
engine and trainer). The 50-step run logs the same key and writes the same sampled_logprob_rollout<N>.json receipts.
"""
import argparse
import glob
import json
import os
import sys

FAULT_REFUSALS = {  # modal_slime_gate.py FAULT_REFUSALS
    "flip_full_logprob_bit": "full-logprob bits differ before the update",
    "drop_weight": "Weight update is missing parameters",
    "corrupt_applied_weight": "applied bytes differ from the source tensor",
    "nonfinite_grad": "nonfinite gradients before the optimizer step",
    "stop_mid_round": "weight update stopped mid-round",
}


def load(gate_dir, pattern):
    out = {}
    for path in sorted(glob.glob(os.path.join(gate_dir, pattern))):
        with open(path, encoding="utf-8") as stream:
            out[os.path.basename(path)] = json.load(stream)
    return out


def verify(gate_dir, *, num_rollout, optimizer_steps, gpus, engine_size):
    problems = []
    syncs = load(gate_dir, "weights_sync*.json")
    prescores = load(gate_dir, "full_logprob_rollout*.json")
    steps = load(gate_dir, "optimizer_step*.rank*.json")
    references = load(gate_dir, "reference_rollout*.json")
    sampled = load(gate_dir, "sampled_logprob_rollout*.json")
    num_engines = gpus // engine_size

    wanted = [f"weights_sync{n}.json" for n in range(1, num_rollout + 2)]
    if sorted(syncs) != wanted:
        problems.append(f"expected syncs {wanted}, got {sorted(syncs)}")
    for name, sync in syncs.items():
        engines = sync.get("engines", [])
        for engine in engines:
            ranks = engine.get("ranks", [])
            if sorted(rank["rank"] for rank in ranks if rank is not None) != list(range(engine_size)):
                problems.append(f"{name}: missing or duplicate engine ranks")
            for rank in ranks:
                if rank is None or rank["verified_parameters"] != rank["parameters"] \
                        or rank["compared_bytes"] != rank["parameter_bytes"]:
                    problems.append(f"{name}: an engine rank did not compare every applied byte: {rank}")
        if len(engines) != num_engines:
            problems.append(f"{name}: {len(engines)} engine receipts, expected {num_engines}")
        versions = sync.get("engine_versions", [])
        if len(versions) != num_engines or any(str(v) != sync["weight_version"] for v in versions):
            problems.append(f"{name}: engines serve {versions}, expected {num_engines} x {sync['weight_version']}")
        if sync["source"]["parameters"] == 0:
            problems.append(f"{name}: empty source stream")
    ordered = [syncs.get(name) for name in wanted]
    # Sync r+1 precedes rollout r: W0 for rollout 0, the updated weights for every later rollout and the last sync.
    steps_before = [0] + [optimizer_steps] * num_rollout
    for name, sync, expected in zip(wanted, ordered, steps_before):
        if sync is not None and sync["successful_steps"] != expected:
            problems.append(f"{name} followed {sync['successful_steps']} optimizer steps, expected {expected}")
    for rollout in range(num_rollout):
        receipt = prescores.get(f"full_logprob_rollout{rollout}.json")
        if receipt is None or receipt.get("status") != "PASS":
            problems.append(f"rollout {rollout}: no passing full-logprob comparison: {receipt}")
            continue
        sync = ordered[rollout]
        if sync is None or receipt["weight_versions"] != [sync["weight_version"]]:
            problems.append(f"rollout {rollout}: rows came from weight versions {receipt['weight_versions']}, "
                            f"expected {None if sync is None else sync['weight_version']}")
        if receipt.get("successful_steps_before") != steps_before[rollout]:
            problems.append(f"rollout {rollout}: compared after {receipt.get('successful_steps_before')} steps")
    expected_steps = {f"optimizer_step{step}.rank{rank}.json" for step in range(1, optimizer_steps + 1) for rank in range(gpus)}
    if set(steps) != expected_steps:
        problems.append(f"optimizer receipts differ from {optimizer_steps} steps x {gpus} ranks: "
                        f"missing {sorted(expected_steps - set(steps))[:4]}, extra {sorted(set(steps) - expected_steps)[:4]}")
    for name, receipt in steps.items():
        if receipt["gradients"]["nonfinite"] or receipt["changed_parameters_all_ranks"] == 0:
            problems.append(f"{name}: gradients or parameter change failed")
    reference = references.get("reference_rollout0.json")
    if reference is None or reference["different"] != 0 or reference["log_prob_elements"] <= 0:
        problems.append(f"reference pass against actor pass before the first update: {reference}")
    for rollout in range(num_rollout):
        receipt = sampled.get(f"sampled_logprob_rollout{rollout}.json")
        if receipt is None or receipt["different"] != 0 or receipt["log_prob_elements"] <= 0:
            problems.append(f"rollout {rollout}: engine sampled-token log-probabilities against the trainer's: {receipt}")
    counts = {name: {key: value for key, value in receipt.items() if isinstance(value, (int, float, str)) or key == "weight_versions"}
              for name, receipt in prescores.items()}
    grad_norms = sorted({(receipt["successful_steps"], receipt["grad_norm"]) for receipt in steps.values()})
    return {"problems": problems, "syncs": len(syncs), "full_logprob_receipts": counts, "reference": reference,
            "sampled_logprob_receipts": sampled, "optimizer_step_receipts": len(steps), "grad_norms": grad_norms}


def logprob_gap(records_dir):
    """Every train/rollout_train_logprobs_abs_diff_* value slime logged in this attempt."""
    rows = []
    for path in sorted(glob.glob(os.path.join(records_dir, "records-*.jsonl"))):
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                metrics = record.get("metrics") or {}
                gap = {key: value for key, value in metrics.items() if "logprob" in key and "abs_diff" in key}
                if gap:
                    rows.append({"rollout_id": record.get("rollout_id"), "train_step": metrics.get("train/step"), **gap})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-dir", required=True)
    parser.add_argument("--fault", default="")
    parser.add_argument("--entry-exit-code", type=int, required=True)
    parser.add_argument("--train-log", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--engine-size", type=int, required=True)
    parser.add_argument("--num-rollout", type=int, required=True)
    parser.add_argument("--optimizer-steps", type=int, required=True)
    parser.add_argument("--out", required=True)
    opts = parser.parse_args()
    verdict = {"fault": opts.fault or None, "entry_exit_code": opts.entry_exit_code}
    if opts.fault:
        with open(opts.train_log, encoding="utf-8", errors="replace") as stream:
            refused = FAULT_REFUSALS[opts.fault] in stream.read()
        verdict.update(negative_check=True, entry_failed=opts.entry_exit_code != 0, refusal_seen=refused,
                       refusal_text=FAULT_REFUSALS[opts.fault])
        verdict["pass"] = opts.entry_exit_code != 0 and refused
    else:
        verdict.update(verify(opts.gate_dir, num_rollout=opts.num_rollout, optimizer_steps=opts.optimizer_steps,
                              gpus=opts.gpus, engine_size=opts.engine_size))
        if opts.entry_exit_code != 0:
            verdict["problems"].insert(0, f"the entry exited {opts.entry_exit_code}")
        verdict["sampled_token_logprob_gap"] = logprob_gap(opts.records)
        gaps = [row[key] for row in verdict["sampled_token_logprob_gap"] for key in row if key.endswith("abs_diff_max")]
        if not gaps or any(gap != 0 for gap in gaps):
            verdict["problems"].append(f"train/rollout_train_logprobs_abs_diff_max must be logged and 0: {gaps}")
        verdict["pass"] = not verdict["problems"]
    with open(opts.out, "w", encoding="utf-8") as stream:
        json.dump(verdict, stream, indent=1, sort_keys=True, default=str)
    print("GATE_VERDICT=" + ("PASS" if verdict["pass"] else "FAIL") + " " + json.dumps(
        {key: verdict[key] for key in ("problems", "reference", "refusal_seen", "entry_failed") if key in verdict}, default=str)[:1500])
    return 0 if verdict["pass"] else 5


if __name__ == "__main__":
    sys.exit(main())
