"""Prepare representative fixed PPO inputs and an exact historical worker snapshot; no runtime imports."""

import argparse
from pathlib import Path

from performance_common import (
    check_files,
    digest,
    external,
    read_json,
    validate_manifest,
    write_json,
)
from ppo_common import select_requests, snapshot_skyrl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded-requests", type=Path, required=True)
    parser.add_argument("--nll-inputs", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, action="append", required=True)
    parser.add_argument("--historical-skyrl-receipt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = external(args.out)
    if out.exists():
        raise ValueError("prepare output must be new")
    out.mkdir(parents=True)
    inputs = read_json(args.nll_inputs)
    requests, selection = select_requests(args.recorded_requests, seed=inputs["seed"])
    fixture = {key: inputs[key] for key in ("seed", "vocab_size", "checkpoint", "config_sha256")}
    fixture.update(schema=1, scope="actual-native-ppo-synthetic-controls", requests=requests, selection=selection,
                   shared_tools={name: digest(Path(__file__).resolve().parent / name) for name in ("performance_common.py", "run_training_performance.py")},
                   controls="Common newly scored old/rollout probabilities; deterministic signed advantages; all response tokens trainable. No historical rewards/masks/optimizer state.")
    write_json(out / "inputs.json", fixture)
    for path in args.base_manifest:
        base = validate_manifest(path)
        runtime = base["skyrl"]
        if base["variant"] == "old-recorded":
            if args.historical_skyrl_receipt:
                runtime = read_json(args.historical_skyrl_receipt)
                original = read_json(base["receipt"]["path"])["skyrl"]
                if any(runtime.get(key) != value for key, value in original.items() if key != "path"):
                    raise ValueError("historical snapshot receipt differs")
                check_files(runtime["path"], runtime["files"])
            else:
                runtime = snapshot_skyrl(base, out / "historical-SkyRL")
        write_json(out / f"{base['variant']}.json", {"base_manifest": {"path": str(path.resolve()), "sha256": digest(path)}, "runtime_skyrl": runtime})
    print(out)


if __name__ == "__main__":
    main()
