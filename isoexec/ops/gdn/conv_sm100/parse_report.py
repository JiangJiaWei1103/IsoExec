"""Merge bench_conv.py's and bench_causal_conv1d_baseline.py's JSON outputs into one per-shape table (docs/sm100-bringup.md section 5's report format)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ours-vllm", type=Path, required=True)
    p.add_argument("--causal-conv1d-pkg", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    ours_vllm = json.loads(args.ours_vllm.read_text())
    by_key = {(r["kind"], r["D"], r["size"]): dict(r) for r in ours_vllm["rows"]}

    if args.causal_conv1d_pkg and args.causal_conv1d_pkg.is_file():
        pkg = json.loads(args.causal_conv1d_pkg.read_text())
        for r in pkg["rows"]:
            key = (r["kind"], r["D"], r["size"])
            cell = by_key.setdefault(key, {"kind": r["kind"], "D": r["D"], "size": r["size"]})
            cell["causal_conv1d_pkg_us"] = r["causal_conv1d_pkg_us"]
            cell["causal_conv1d_pkg_samples_us"] = r["causal_conv1d_pkg_samples_us"]
            cell["causal_conv1d_pkg_gpu_uuid"] = r["gpu_uuid"]

    rows_out = []
    for cell in by_key.values():
        baselines = {
            k[: -len("_us")]: v
            for k, v in cell.items()
            if k.endswith("_us") and not k.endswith("samples_us") and k != "ours_us"
        }
        if baselines and "ours_us" in cell:
            best_name, best_us = min(baselines.items(), key=lambda kv: kv[1])
            cell["best_baseline"] = best_name
            cell["best_baseline_us"] = best_us
            cell["ratio_ours_over_best_baseline"] = cell["ours_us"] / best_us
        rows_out.append(cell)
    rows_out.sort(key=lambda r: (r["kind"], r["D"], r["size"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows_out}, indent=2))
    print(f"wrote {len(rows_out)} rows to {args.out}")


if __name__ == "__main__":
    main()
