"""Read local result.json files and check both models' recorded C512 ratio >= 0.9.

This runs no benchmark and does not establish bitwise parity. Input records must
come from the existing full-model runner; component timings cannot pass.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

MODELS = frozenset({"Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-35B-A3B-Base"})
THRESHOLD = 0.9


def _positive(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def check_result(result: dict, source_sha256: str) -> dict:
    """Check recorded measurements, preserving model identity and deriving the ratio again."""
    problems = []

    def require(condition, message):
        if not condition:
            problems.append(message)

    manifest = result.get("manifest") or {}
    model = (manifest.get("model") or {}).get("repo")
    require(model in MODELS, "unexpected or missing model")
    require(result.get("stage") == "run" and result.get("complete") is True,
            "full-model run is incomplete")
    source = (manifest.get("isoexec_src") or {}).get("sha256")
    prepare = manifest.get("prepare") or {}
    require(source == source_sha256, "runtime source differs from the requested source")
    require(prepare.get("complete") is True
            and (prepare.get("isoexec_src") or {}).get("sha256") == source
            and prepare.get("config_sha256") == result.get("config_sha256")
            and bool(result.get("config_sha256")), "CPU prepare does not match this run")
    gpus = manifest.get("gpus") or []
    require(len(gpus) == 4 and all("H200" in gpu.get("name", "") for gpu in gpus)
            and len({gpu.get("uuid") for gpu in gpus if gpu.get("uuid")}) == 4,
            "expected four H200 GPUs")
    arms = {}
    for key, record in result.items():
        if key.startswith("arm_") and isinstance(record, dict):
            kind = record.get("kind")
            require(kind in ("native", "isoexec") and kind not in arms, "ambiguous benchmark arms")
            arms[kind] = record
    require(set(arms) == {"native", "isoexec"}, "both Native and IsoExec are required")
    measured = {}
    for kind in ("native", "isoexec"):
        arm = arms.get(kind) or {}
        point = (arm.get("points") or {}).get("512") or {}
        window = point.get("measured") or {}
        measured[kind] = window
        require(arm.get("ready") is True and arm.get("resolved_problems") == []
                and arm.get("argv_problems") == [], f"{kind}: server checks did not pass")
        require(point.get("client_concurrency") == 512 and point.get("num_prompts") == 2560
                and point.get("warmup_requests") == 512, f"{kind}: not the C512 matrix workload")
        require(window.get("accepted") is True and window.get("returncode") == 0,
                f"{kind}: measured window was not accepted")
        decode = window.get("decode") or {}
        require(_positive(decode.get("decode_batches")) and decode.get("graph_fraction") == 1,
                f"{kind}: full decode graph coverage was not recorded")
        capacity = arm.get("capacity") or {}
        running = capacity.get("resolved_max_running_requests")
        captured = capacity.get("decode_cuda_graph_bs") or []
        require(type(running) is int and running > 0 and bool(captured)
                and all(type(bs) is int and 0 < bs <= running for bs in captured)
                and max(captured) == capacity.get("resolved_cuda_graph_max_bs_decode") == running
                and capacity.get("log_max_running_requests") == running,
                f"{kind}: decode graph maximum does not match resolved R")
        rate, duration, tokens = (window.get(key) for key in
                                  ("output_throughput", "duration", "total_output_tokens"))
        require(type(tokens) is int and all(_positive(x) for x in (rate, duration, tokens))
                and math.isclose(rate, tokens / duration, rel_tol=1e-6),
                f"{kind}: output_throughput does not match measured tokens/duration")
    native, isoexec = measured["native"], measured["isoexec"]
    require(bool(native.get("requests_sha256"))
            and native.get("requests_sha256") == isoexec.get("requests_sha256"),
            "Native/IsoExec request manifests differ or are missing")
    ratio = (isoexec["output_throughput"] / native["output_throughput"]
             if all(_positive(w.get("output_throughput")) for w in measured.values()) else None)
    if ratio is not None and not _positive(ratio):
        require(False, "throughput ratio is not finite and positive")
        ratio = None
    return {"model": model, "ratio": ratio, "measurement_checks_passed": not problems,
            "throughput_target_verified": not problems and ratio is not None and ratio >= THRESHOLD,
            # Preserve the existing runner's allow_compiles policy: these costs
            # are already included in the measured wall time, never subtracted.
            "windows": {kind: {key: window.get(key) for key in
                ("serving_time_compiles", "compiler_cache_changes", "retractions")}
                for kind, window in measured.items()},
            "problems": problems}


def check_results(results: list[dict], source_sha256: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("source_sha256 must be the requested release's full SHA256")
    rows = [check_result(result, source_sha256) for result in results]
    models = [row["model"] for row in rows]
    complete = len(models) == len(MODELS) and set(models) == MODELS
    return {"threshold": THRESHOLD, "client_concurrency": 512, "source_sha256": source_sha256,
            "models": rows, "both_models_present": complete,
            "throughput_target_verified": complete and all(row["throughput_target_verified"] for row in rows),
            "bitwise_parity_verified_by_this_check": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--source-sha256", required=True,
                        help="SHA256 from the requested release's CPU prepare receipt")
    args = parser.parse_args()
    try:
        report = check_results([json.loads(path.read_text()) for path in args.results], args.source_sha256)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report = {"throughput_target_verified": False, "error": str(exc)}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["throughput_target_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
