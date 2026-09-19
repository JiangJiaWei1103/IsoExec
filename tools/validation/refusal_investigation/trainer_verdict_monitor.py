"""Retain small trainer weight/provenance evidence; one invocation is one read-only poll."""

import argparse
import datetime
import json
import os
import re
from pathlib import Path

PHASES = ("before-finalize", "after-finalize", "after-step")
KINDS = ("sync", "provenance", "scoring")


def mismatch_summary(value):
    if not isinstance(value, (dict, list)):
        raise TypeError("mismatch collection missing or invalid")
    return {"count": len(value), "examples": list(value)[:8]}


def summarize(kind, value):
    if not isinstance(value, dict):
        raise TypeError("receipt is not an object")
    result = {}
    if kind in PHASES:
        result.update(
            verdict=value["verdict"],
            weight_version=value["version"],
            update=value["update"],
            phase=value["phase"],
            failures=mismatch_summary(value["failures"]),
            nonfinite=mismatch_summary(value["nonfinite"]),
            tensor_hash_count=len(value["hashes"]),
            layout_parameter_count=len(value["layout"]),
            seconds=value.get("seconds"),
            error=value.get("error"),
            persistence_errors=value.get("persistence_errors", []),
            dump_count=len(value.get("dumps", [])),
        )
        if result["error"] or any(result["persistence_errors"]):
            result["verdict"] = "trainer-update-diagnostic-failure"
    elif kind == "sync":
        result["weight_version"] = value["weight_version"]
        result["physical_mismatches"] = mismatch_summary(value["physical_mismatches"])
        result["storage_mismatches"] = mismatch_summary(value["storage"]["physical_mismatches"])
        transport = value.get("transport")
        result["transport_complete"] = isinstance(transport, dict) and bool(transport.get("digest"))
        result["transport"] = transport
        result["hash_seconds"] = value["hash_seconds"]
        result["verdict"] = (
            "trainer-sync-mismatch"
            if result["physical_mismatches"]["count"] or result["storage_mismatches"]["count"]
            else "clean"
            if result["transport_complete"]
            else "pending-transport"
        )
    else:
        result["verdict"] = value["verdict"]
        result["mismatches"] = mismatch_summary(value["mismatches"])
        if kind == "scoring":
            result["weight_version"] = value["weight_version"]
            result["sync_physical_mismatches"] = mismatch_summary(value["sync_physical_mismatches"])
            result["storage_mismatches"] = mismatch_summary(value["storage"]["physical_mismatches"])
            result["hash_seconds"] = value["hash_seconds"]
        else:
            for key in (
                "destination_tensors",
                "multisource_targets",
                "fragments",
                "source_hash_seconds",
                "output_hash_seconds",
                "exchanged_manifest_bytes",
                "table_sha256",
            ):
                if key in value:
                    result[key] = value[key]
    result["clean"] = result["verdict"] == "clean" and not any(
        val["count"]
        for val in result.values()
        if isinstance(val, dict) and "count" in val and val is not result.get("transport")
    )
    return result


def coverage_for(records, pending, expected_ranks, identity, required):
    by_step = {}
    for path, record in records.items():
        if identity not in record:
            continue
        step = record[identity]
        by_step.setdefault(step, {}).setdefault(record["rank"], {}).setdefault(record["kind"], []).append(
            (path, record)
        )
    coverage = {}
    for step in range(1, max(by_step, default=0) + 1):
        ranks = by_step.get(step, {})
        missing, unclean, ambiguous, versions = {}, [], [], {}
        for rank in range(expected_ranks):
            kinds = ranks.get(rank, {})
            missing[str(rank)] = [kind for kind in required if kind not in kinds]
            for kind, entries in kinds.items():
                if len(entries) != 1:
                    ambiguous.append({"rank": rank, "kind": kind, "pids": [r["pid"] for _, r in entries]})
                for path, record in entries:
                    if not record["summary"]["clean"] or record.get("observed_faults") or path in pending:
                        unclean.append(
                            {
                                "rank": rank,
                                "kind": kind,
                                "verdict": record["summary"]["verdict"],
                                "retry_pending": path in pending,
                            }
                        )
                    version = record["summary"].get("weight_version")
                    if version:
                        versions.setdefault(version, []).append({"rank": rank, "kind": kind})
        unexpected = sorted(set(ranks) - set(range(expected_ranks)))
        coverage[str(step)] = {
            "observed_ranks": sorted(ranks),
            "missing_by_rank": {r: kinds for r, kinds in missing.items() if kinds},
            "unclean": unclean,
            "ambiguous_process_receipts": ambiguous,
            "weight_versions": versions,
            "unexpected_ranks": unexpected,
            "complete_clean": not any(missing.values())
            and not unclean
            and not ambiguous
            and not unexpected
            and len(versions) == 1,
        }
    return coverage


def poll(root, output, *, expected_ranks=8, target_steps=50, run_path=None):
    root, output = root.resolve(), output.resolve()
    if (
        output.is_relative_to(root)
        or output.is_relative_to(Path("/home/ray/default"))
        or (run_path and output.is_relative_to(Path(run_path).resolve()))
    ):
        raise ValueError("monitor output must be external to artifacts and workspace")
    previous = json.loads(output.read_text()) if output.exists() else {}
    if previous and previous["artifact_root"] != str(root):
        raise ValueError("refusing to mix different runs in one monitor file")
    records = previous.get("files", {})
    # Last successfully parsed receipts survive rotation and failed/in-progress rewrites.
    pending, present, parsed, cached = {}, set(), 0, 0
    for kind in (*KINDS, *PHASES):
        window = "update" if kind in PHASES else "step"
        for path in sorted((root / ".trainer").glob(f"rank*-pid*/{window}*/{kind}.json")):
            relative = str(path.relative_to(root))
            match = re.fullmatch(r"\.trainer/rank(\d+)-pid(\d+)/(?:step|update)(\d+)/([\w-]+)\.json", relative)
            if match is None:
                continue
            rank, pid, step = map(int, match.groups()[:3])
            present.add(relative)
            try:
                stat = path.stat()
                signature = [stat.st_mtime_ns, stat.st_size]
                if records.get(relative, {}).get("signature") == signature:
                    cached += 1
                    continue
                value = json.loads(path.read_text())
                after = path.stat()
                if [after.st_mtime_ns, after.st_size] != signature:
                    raise ValueError("receipt changed while being read")
                summary = summarize(kind, value)
                if kind in PHASES and (value["rank"] != rank or value["update"] != step or value["phase"] != kind):
                    raise ValueError("update receipt identity differs from its path")
                record = {
                    window: step,
                    "rank": rank,
                    "pid": pid,
                    "kind": kind,
                    "signature": signature,
                    "summary": summary,
                }
                # A clean later rewrite must not erase an earlier observed mismatch.
                prior = records.get(relative, {})
                faults = prior.get("observed_faults", [])
                verdict = summary["verdict"]
                if (
                    not summary["clean"]
                    and verdict not in ("pending", "pending-transport", "source-verified")
                    and summary not in faults
                ):
                    faults.append(summary)
                if faults:
                    record["observed_faults"] = faults
                records[relative] = record
                parsed += 1
            except (OSError, ValueError, KeyError, TypeError) as exc:
                pending[relative] = f"{type(exc).__name__}: {exc}"
    faults = [
        {
            "path": path,
            "step": record.get("step"),
            "update": record.get("update"),
            "rank": record["rank"],
            "kind": record["kind"],
            "verdicts": [v["verdict"] for v in record["observed_faults"]],
        }
        for path, record in records.items()
        if record.get("observed_faults")
    ]
    coverage = coverage_for(records, pending, expected_ranks, "step", KINDS)
    updates = coverage_for(records, pending, expected_ranks, "update", PHASES)
    clean = sorted(int(step) for step, value in coverage.items() if value["complete_clean"])
    missing_target = sorted(set(range(1, target_steps + 1)) - set(clean))
    result = {
        "schema": 2,
        "polled_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "artifact_root": str(root),
        "run_path": run_path,
        "expected_ranks": expected_ranks,
        "target_steps": target_steps,
        "parsed_this_poll": parsed,
        "cache_hits_this_poll": cached,
        "retained_rotated_receipts": sum(path not in present for path in records),
        "pending_reads_retry_next_poll": pending,
        "observed_faults": faults,
        "complete_clean_trainer_steps": clean,
        "missing_or_unclean_target_steps": missing_target,
        "trainer_diagnostics_complete_through_target": not missing_target and not faults and not pending,
        "scope": "Trainer diagnostics only; this does not establish optimizer completion, engine/gate health, or production success.",
        "coverage_by_step": coverage,
        "coverage_by_update": updates,
        "complete_clean_updates": sorted(int(n) for n, v in updates.items() if v["complete_clean"]),
        "missing_or_unclean_observed_updates": sorted(int(n) for n, v in updates.items() if not v["complete_clean"]),
        "files": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-ranks", type=int, default=8)
    parser.add_argument("--target-steps", type=int, default=50)
    args = parser.parse_args()
    if args.expected_ranks < 1 or args.target_steps < 50:
        parser.error("expected ranks must be positive and target steps at least 50")
    result = poll(
        args.artifact_root,
        args.output,
        expected_ranks=args.expected_ranks,
        target_steps=args.target_steps,
        run_path=str(args.run.resolve()),
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("files", "coverage_by_step", "coverage_by_update")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
