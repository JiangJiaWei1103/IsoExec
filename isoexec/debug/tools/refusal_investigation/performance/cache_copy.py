"""Private copies of quiescent caches; no runtime imports or compatibility claims."""

import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(source, families=None):
    roots = [source] if families is None else [source / family for family in families if (source / family).exists()]
    entries = [entry for root in roots for entry in (root, *root.rglob("*"))]
    if any(path.is_symlink() for path in entries):
        raise ValueError("Selected kernel cache contains a symlink")
    return {str(path.relative_to(source)): digest(path) for path in sorted(entries) if path.is_file()}


def clone_cache(source, target, *, families=None):
    """Copy verified bytes to new inodes and relocate only copied Triton group paths.

    The caller owns run qualification and source/ABI compatibility. Source hashes
    before and after copying detect changes; they do not grant permission to copy
    a live build directory.
    """
    source, target = Path(source).resolve(), Path(target).resolve()
    if target.exists() or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Use separate source and fresh destination cache directories")
    before = inventory(source, families)
    if not before:
        raise ValueError("Selected kernel cache is empty")
    size = sum((source / name).stat().st_size for name in before)
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < size + (1 << 30):
        raise OSError("Insufficient independent cache copy space")
    if families is None:
        shutil.copytree(source, target, copy_function=shutil.copy2)
    else:
        target.mkdir()
        for family in families:
            if (source / family).is_dir():
                shutil.copytree(source / family, target / family, copy_function=shutil.copy2)
    for name, expected in before.items():
        old, new = source / name, target / name
        if (old.stat().st_dev, old.stat().st_ino) == (new.stat().st_dev, new.stat().st_ino):
            raise ValueError(f"Copy shares a source inode: {name}")
        if digest(new) != expected:
            raise ValueError(f"Copied bytes differ: {name}")
    groups = []
    for path in sorted((target / "triton").rglob("__grp__*.json")):
        value = json.loads(path.read_text())
        for key, original in value["child_paths"].items():
            old = Path(original).resolve()
            if not old.is_relative_to(source):
                raise ValueError("Triton group references a different cache")
            relative = str(old.relative_to(source))
            if relative not in before or digest(target / relative) != before[relative]:
                raise ValueError("Triton child was not copied faithfully")
            value["child_paths"][key] = str(target / relative)
        path.write_text(json.dumps(value) + "\n")
        groups.append(str(path.relative_to(target)))
    if inventory(source, families) != before:
        raise ValueError("Source cache changed during cloning")
    return {
        "source": str(source),
        "destination": str(target),
        "copied_files": len(before),
        "copied_bytes": size,
        "relocated_groups": groups,
        "source_unchanged": True,
        "independent_inodes": True,
        "all_copied_bytes_verified_before_relocation": True,
        "source_manifest_sha256": hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
    }
