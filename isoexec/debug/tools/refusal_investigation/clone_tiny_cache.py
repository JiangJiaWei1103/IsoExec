"""Copy a completed tiny smoke's cache into a fresh run; relocate copied Triton groups."""

import argparse
import json
from pathlib import Path

from performance.cache_copy import clone_cache


def clone(source_run, destination_run):
    source_run, destination_run = source_run.resolve(), destination_run.resolve()
    external = Path("/mnt/local_store").resolve()
    if not all(path.is_relative_to(external) for path in (source_run, destination_run)):
        raise ValueError("Both runs must be under /mnt/local_store")
    if source_run.is_relative_to(destination_run) or destination_run.is_relative_to(source_run):
        raise ValueError("Run directories must be separate")
    if json.loads((source_run / "exit.json").read_text())["exit_code"] != 0:
        raise ValueError("Source run did not exit successfully")
    if json.loads((source_run / "refusal-integration-gate.json").read_text())["status"] != "PASS":
        raise ValueError("Source run did not pass refusal verification")
    if any(
        (destination_run / name).exists() for name in ("build", "run.log", "launcher.log", "gate.json", "exit.json")
    ):
        raise ValueError("Destination must not contain a cache or prior run")
    source, destination = source_run / "build", destination_run / "build"
    result = clone_cache(source, destination)
    result["scope"] = (
        "Completed tiny smoke cache only; caller must separately qualify runtime/kernel source compatibility."
    )
    (destination_run / "cache-clone.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--destination-run", type=Path, required=True)
    args = parser.parse_args()
    result = clone(args.source_run, args.destination_run)
    print(json.dumps({k: v for k, v in result.items() if k != "relocated_groups"}, indent=2))


if __name__ == "__main__":
    main()
