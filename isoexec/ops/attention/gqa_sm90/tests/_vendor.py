"""Regenerate ``gqa_sm90/fa3`` from a FlashAttention checkout and check it against PROVENANCE.json.

``python -m isoexec.ops.attention.gqa_sm90.tests._vendor <flash-attention checkout>`` rewrites the
vendored tree: it copies exactly the files listed in PROVENANCE.json from ``hopper/`` (and the
repository LICENSE/AUTHORS), applies the rewrite rules in order, and refreshes both hashes. The
checkout must be at ``upstream.commit``. CI-free re-diff: ``ISOEXEC_FA3_UPSTREAM=<checkout> pytest
tests/test_vendor_cpu.py``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

FA3_DIR = Path(__file__).resolve().parents[1] / "fa3"
PROVENANCE = FA3_DIR / "PROVENANCE.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load() -> dict:
    return json.loads(PROVENANCE.read_text())


def upstream_path(checkout: Path, name: str) -> Path:
    """Repository-level files sit at the checkout root; everything else under ``hopper/``."""
    return checkout / name if name in ("LICENSE", "AUTHORS") else checkout / "hopper" / name


def rewrite(name: str, data: bytes, rules: list) -> bytes:
    for rule in rules:
        if rule["file"] == name:
            old, new = rule["old"].encode(), rule["new"].encode()
            if data.count(old) != 1:
                raise ValueError(f"rewrite rule {rule['old']!r} matches {data.count(old)} times in {name}")
            data = data.replace(old, new)
    return data


def vendored_name(name: str) -> str:
    """LICENSE/AUTHORS get a .txt suffix so the wheel's package-data globs carry them."""
    return f"{name}.txt" if name in ("LICENSE", "AUTHORS") else name


def regenerate(checkout: Path) -> None:
    prov = load()
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != prov["upstream"]["commit"]:
        raise SystemExit(f"{checkout} is at {head}, PROVENANCE pins {prov['upstream']['commit']}")
    for entry in prov["files"]:
        raw = upstream_path(checkout, entry["file"]).read_bytes()
        out = rewrite(entry["file"], raw, prov["rewrite_rules"])
        dest = FA3_DIR / vendored_name(entry["file"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(out)
        entry["upstream_sha256"], entry["vendored_sha256"] = sha256(raw), sha256(out)
    PROVENANCE.write_text(json.dumps(prov, indent=2) + "\n")


if __name__ == "__main__":
    regenerate(Path(sys.argv[1]))
