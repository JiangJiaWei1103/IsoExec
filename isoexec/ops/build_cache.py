"""Writable, source-isolated build directories for native IsoExec extensions."""

import hashlib
import os
from pathlib import Path


def sm90_build_dir(
    override: str, family: str, tag: str, source: Path, *, append_tag_to_override: bool = False
) -> Path:
    """Honor an explicit cache path, else use PyTorch's cache root and isolate sources."""
    configured = os.environ.get(override)
    if configured:
        path = Path(configured).expanduser()
        return path / tag if append_tag_to_override else path

    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if root:
        cache = Path(root).expanduser()
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torch_extensions"

    # The job checkout itself is ephemeral; hash source bytes, not its path, so
    # identical bundles share a compiled cache without mixing different kernels.
    source = source.resolve()
    digest = hashlib.sha256()

    def record(payload: bytes) -> None:
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix in {
            ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".inl"
        }:
            record(os.fsencode(path.relative_to(source)))
            record(path.read_bytes())
    return cache / "isoexec" / family / f"{tag}-{digest.hexdigest()[:16]}"
