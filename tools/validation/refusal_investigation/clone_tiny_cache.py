"""Copy a completed tiny smoke's cache into a fresh run; relocate copied Triton groups."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    if any((destination_run / name).exists() for name in ("build", "run.log", "launcher.log", "gate.json", "exit.json")):
        raise ValueError("Destination must not contain a cache or prior run")
    source, destination = source_run / "build", destination_run / "build"
    entries = sorted(source.rglob("*"))
    if not entries or any(path.is_symlink() for path in entries):
        raise ValueError("Source cache must be nonempty and contain no symlinks")
    files = [path for path in entries if path.is_file()]
    before = {str(path.relative_to(source)): digest(path) for path in files}
    total_bytes = sum(path.stat().st_size for path in files)
    destination_run.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination_run).free < total_bytes + (1 << 30):
        raise OSError("Insufficient room for an independent cache copy")
    # copy2 preserves useful build timestamps, but copies bytes to new inodes.
    shutil.copytree(source, destination, copy_function=shutil.copy2)
    for relative, sha in before.items():
        old, new = source / relative, destination / relative
        if (old.stat().st_dev, old.stat().st_ino) == (new.stat().st_dev, new.stat().st_ino):
            raise ValueError(f"Copy shares a source inode: {relative}")
        if digest(new) != sha:
            raise ValueError(f"Copied bytes differ: {relative}")
    groups = []
    for path in sorted((destination / "triton").rglob("__grp__*.json")):
        value = json.loads(path.read_text())
        children = value["child_paths"]
        for name, old in children.items():
            old_path = Path(old).resolve()
            if not old_path.is_relative_to(source):
                raise ValueError(f"Triton group references another cache: {old}")
            relative = str(old_path.relative_to(source))
            new_path = destination / relative
            if not new_path.is_file() or digest(new_path) != before[relative]:
                raise ValueError(f"Invalid copied Triton target: {new_path}")
            children[name] = str(new_path)
        path.write_text(json.dumps(value) + "\n")
        groups.append(str(path.relative_to(destination)))
    after = {str(path.relative_to(source)): digest(path) for path in sorted(source.rglob("*")) if path.is_file()}
    if before != after:
        raise ValueError("Source cache changed during cloning")
    result = {
        "source": str(source),
        "destination": str(destination),
        "copied_files": len(files),
        "copied_bytes": total_bytes,
        "relocated_groups": groups,
        "source_unchanged": True,
        "independent_inodes": True,
        "all_copied_bytes_verified_before_relocation": True,
        "source_manifest_sha256": hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
        "scope": "Completed tiny smoke cache only; caller must separately qualify runtime/kernel source compatibility.",
    }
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
