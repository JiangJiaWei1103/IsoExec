"""Validate a completed TP1 tiny PPO smoke using saved receipts, without CUDA imports."""

import argparse
import csv
import json
import math
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def verify_process_provenance(process, prewarm):
    provenance = process["extension_provenance"]
    assert provenance["complete"] is True, "Loaded-binary provenance is incomplete"
    assert not provenance["conflicting_paths"], "Conflicting mapped binary identities"
    libraries = provenance["libraries"]
    assert libraries and all(lib["status"] == "verified" and lib.get("sha256") for lib in libraries)
    helpers = [lib for lib in libraries if Path(lib["path"]).name.startswith("cuda_utils.")]
    for helper in helpers:
        assert not helper["deleted"] and not helper["mapped_path"].endswith(" (deleted)")
        assert not helper.get("pathname_replaced"), "Prewarmed helper pathname was replaced"
        assert all(helper[key] == prewarm[key] for key in ("path", "device", "inode", "sha256"))
        assert helper["file_identity"][:3] == [prewarm["device"], prewarm["inode"], prewarm["size"]]
    return len(helpers)


def process_receipts(value):
    if isinstance(value, dict):
        if "pid" in value and ("extensions" in value or "handshakes" in value):
            yield value
        else:
            for child in value.values():
                yield from process_receipts(child)
    elif isinstance(value, list):
        for child in value:
            yield from process_receipts(child)


def verify(out):
    gate = read(out / "gate.json")
    assert gate["status"] == "PASS" and gate["global_step"] == 1
    assert gate["metrics"]["minibatch_rollout_logprobs_abs_diff_max"] == 0
    assert math.isfinite(gate["metrics"]["grad_norm"]) and gate["metrics"]["grad_norm"] > 0
    assert gate["changed_weight_tensors"] > 0 and "lm_head.weight" in gate["changed_weight_names"]
    engines = list((out / "refusals").glob("*/.engine/step1/rank*/pre-sleep.json"))
    assert len(engines) == 1, f"Expected one engine receipt, found {len(engines)}"
    pre = read(engines[0])
    post = read(engines[0].with_name("post-sync.json"))
    assert pre["verdict"] == "clean" and post["post_sync"] == pre["pre_sleep"]
    assert post["source_hashes"] and not post["sync_mismatches"]
    trace = [json.loads(line) for line in Path(pre["trace"]["path"]).read_text().splitlines()]
    assert trace and len(trace) == pre["trace"]["steps"]
    scheduled = {rid for row in trace for rid in row["request_ids"]}
    root = engines[0].parents[3]
    outputs = [
        json.loads(line)
        for p in root.glob(".client-*/step1/request-outputs.jsonl")
        for line in p.read_text().splitlines()
    ]
    ids = {row["request_id"] for row in outputs}
    assert len(outputs) == len(ids) == 4
    assert ids == scheduled == set(pre["trace"]["request_aliases"])
    scoring = list(root.glob(".trainer/*/step1/scoring.json"))
    assert len(scoring) == 1 and read(scoring[0])["verdict"] == "clean"
    provenance = list(root.glob(".trainer/*/step*/provenance.json"))
    assert provenance and all(read(p)["verdict"] == "clean" for p in provenance)
    phases = ("before-finalize", "after-finalize", "after-step")
    updates = {phase: list(root.glob(f".trainer/*/update1/{phase}.json")) for phase in phases}
    assert all(len(paths) == 1 for paths in updates.values()), "Missing optimizer boundary receipt"
    assert all(read(paths[0])["verdict"] == "clean" for paths in updates.values())
    process = pre["process_receipt"]
    prewarm = read(out / "triton-prewarm.json")
    assert verify_process_provenance(process, prewarm) == 1, "Engine must retain the prewarmed CUDA helper"
    checked_processes = []
    for path in root.rglob("*.json"):
        for saved in process_receipts(read(path)):
            helpers = verify_process_provenance(saved, prewarm)
            checked_processes.append(
                {"path": str(path.relative_to(root)), "pid": saved["pid"], "cuda_helpers": helpers}
            )
    assert process["handshakes"]["local"] and process["handshakes"]["peer"]
    extensions = process["extensions"]
    private = {}
    for family in ("moe", "gdn", "norms", "conv", "logprobs", "rope"):
        matches = {p: digest for p, digest in extensions.items() if Path(p).name == f"isoexec_{family}_sm90_cuda.so"}
        assert len(matches) == 1, f"Missing verified {family} extension"
        assert Path(next(iter(matches))).resolve().is_relative_to((out / "build" / family).resolve())
        private.update(matches)
    trainer_pid = int(re.search(r"-pid(\d+)$", scoring[0].parent.parent.name)[1])
    pids = {int(process["pid"]), trainer_pid}
    gpu_indices = {
        row[1].strip(): int(row[0]) for row in csv.reader((out / "gpu-index-uuid.csv").read_text().splitlines())
    }
    assignments = {}
    for row in csv.reader((out / "gpu-assignments.log").read_text().splitlines()):
        if len(row) == 3 and row[0].strip().isdigit() and int(row[0]) in pids:
            assignments.setdefault(int(row[0]), set()).add(gpu_indices[row[1].strip()])
    assert set(assignments) == pids, "Missing actual engine/trainer GPU observations"
    assert len(set.union(*assignments.values())) == 1, "TP1 colocated actors used multiple physical GPUs"
    result = {
        "status": "PASS",
        "steps": 1,
        "requests": len(ids),
        "scheduler_steps": len(trace),
        "engine_verdict": pre["verdict"],
        "trainer_scoring": "clean",
        "provenance_receipts": len(provenance),
        "optimizer_phases": list(phases),
        "changed_weight_tensors": gate["changed_weight_tensors"],
        "actual_physical_gpu_by_pid": {str(pid): sorted(gpus) for pid, gpus in assignments.items()},
        "private_sm90_extensions": private,
        "extension_provenance_complete": True,
        "checked_process_receipts": checked_processes,
        "trainer_process_receipts_available": any(p["path"].startswith(".trainer/") for p in checked_processes),
        "prewarmed_cuda_utils": prewarm,
    }
    (out / "refusal-integration-gate.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(Path("/mnt/local_store").resolve()):
        parser.error("output must be under /mnt/local_store")
    print(json.dumps(verify(out), indent=2))


if __name__ == "__main__":
    main()
