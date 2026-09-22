"""Environment, source receipts and CPU preparation for production launchers."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

# Only deployment/library settings cross the launcher boundary. Numerical
# overrides and credentials must be configured explicitly by the caller.
INHERITED = (
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "PATH",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "LIBRARY_PATH",
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "CUDA_HOME",
    "CUDNN_PATH",
    "CUDA_LIB_PATH",
    "CC",
    "CXX",
    "MAX_JOBS",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "UV_CACHE_DIR",
    "UV_PROJECT_ENVIRONMENT",
    "VIRTUAL_ENV",
    "ISOEXEC_FLA_SOURCE",
    "NVTE_FLASH_ATTN",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_receipt(root: Path) -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode().split("\0")
    files = {name: digest(root / name) for name in sorted(set(names)) if name and (root / name).is_file()}
    return {
        "root": str(root),
        "head": git("rev-parse", "HEAD").decode().strip(),
        "status": git("status", "--porcelain").decode(),
        "file_sha256": files,
    }


def literal(value) -> str:
    """Hydra dictionaries require bare keys; string values remain quoted."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{literal(val)}" for key, val in value.items()) + "}"
    return json.dumps(value)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def extract_resolved_config(stdout: Path, destination: Path) -> None:
    from omegaconf import OmegaConf

    lines = stdout.read_text().splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.startswith("model_engine:")]
    if len(starts) != 1:
        raise ValueError(f"expected one top-level model_engine: marker, found {len(starts)}")
    config = OmegaConf.create("".join(lines[starts[0] :]))
    required = {"model_engine", "actor_rollout_ref", "data", "algorithm", "trainer", "ray_kwargs"}
    if not OmegaConf.is_dict(config) or not required.issubset(config.keys()):
        raise ValueError("native Hydra output is missing expected root configuration keys")
    destination.write_text(OmegaConf.to_yaml(config, resolve=True))


def prewarm_cuda_utils(out: Path, env: dict[str, str]) -> None:
    code = """
import hashlib, json, os, sys
from pathlib import Path
import torch
from triton.backends.nvidia.driver import CudaUtils
assert not torch.cuda.is_initialized()
CudaUtils()
assert not torch.cuda.is_initialized()
paths = {line.split(None, 5)[5] for line in Path('/proc/self/maps').read_text().splitlines()
         if len(line.split(None, 5)) == 6 and '/cuda_utils.' in line}
assert len(paths) == 1 and not next(iter(paths)).endswith(' (deleted)'), paths
path = Path(next(iter(paths)))
assert path.is_relative_to(Path(os.environ['TRITON_CACHE_DIR']).resolve())
stat = path.stat()
receipt = {'path': str(path), 'device': stat.st_dev, 'inode': stat.st_ino,
           'size': stat.st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
           'cuda_initialized': torch.cuda.is_initialized()}
Path(sys.argv[1]).write_text(json.dumps(receipt, indent=2) + '\\n')
"""
    with (out / "triton-prewarm.log").open("w") as log:
        subprocess.run(
            [sys.executable, "-B", "-c", code, str(out / "triton-prewarm.json")],
            env={**env, "CUDA_VISIBLE_DEVICES": ""},
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
