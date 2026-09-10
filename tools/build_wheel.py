#!/usr/bin/env python3
"""Build and verify a wheel with all staging files under mounted storage."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/local_store/isoexec-bringup"))
    args = parser.parse_args()
    storage = Path("/mnt/local_store")
    root = args.root.resolve()
    if not storage.is_dir() or not root.is_relative_to(storage.resolve()):
        parser.error("--root must be under mounted /mnt/local_store")
    repo = Path(__file__).resolve().parents[1]
    temporary = root / "tmp"
    destination = root / "dist"
    temporary.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(temporary), PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="wheel-source-", dir=temporary) as stage:
        source = Path(stage)
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(repo / name, source / name)
        shutil.copytree(
            repo / "isoexec", source / "isoexec", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
        )
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--outdir", str(destination), str(source)], env=env, check=True
        )
    import tomllib

    version = tomllib.loads((repo / "pyproject.toml").read_text())["project"]["version"]
    wheel = destination / f"isoexec-{version}-py3-none-any.whl"
    subprocess.run(
        [sys.executable, str(repo / "tools/check_wheel.py"), str(wheel), "--out", str(root / "wheel-receipt.json")],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
