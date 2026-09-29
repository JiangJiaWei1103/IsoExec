"""Writable, source-isolated build directories for native IsoExec extensions, and the one nvcc
profile all six SM90 kernel packages are compiled under."""

import hashlib
import os
import sys
from pathlib import Path
from threading import Lock
from typing import Sequence
from unittest.mock import patch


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


# Preserve subnormals and separate multiply/add rounding in every SM90 build.
NUMERICS_FLAGS = ("--ftz=false", "--fmad=false")

#: Diagnostics only -- line tables in the cubin and ptxas' register/spill report. They reach the
#: build log, never the generated arithmetic.
DIAGNOSTIC_FLAGS = ("-lineinfo", "-Xptxas=-v,-warn-spills")

_BUILD_LOCK = Lock()


def build_sm90_extension(
    family: str,
    module_file: str,
    sources: Sequence[str],
    *,
    include_csrc: bool = False,
    include_cccl: bool = False,
    extra_cuda_flags: Sequence[str] = (),
):
    """Build and load sources from the caller's sibling csrc directory with the shared SM90 profile.
    Package extension() functions cache this call; importing declarations never builds a kernel."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    upper = family.upper()
    src = Path(module_file).resolve().parent / "csrc"
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    build = sm90_build_dir(f"ISOEXEC_{upper}_SM90_BUILD_DIR", f"{family}-sm90", tag, src)
    build.mkdir(parents=True, exist_ok=True)
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"

    includes = []
    if include_csrc:
        includes.append(str(src))
    if include_cccl:
        # The newer CCCL shipped beside the toolkit, when the toolkit ships one at all.
        cccl = Path(CUDA_HOME or "/usr/local/cuda") / "include" / "cccl"
        if cccl.is_dir():
            includes.append(str(cccl))

    with _BUILD_LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "9.0a"}):
        return load(
            name=f"isoexec_{family}_sm90_cuda",
            sources=[str(src / f) for f in sources],
            build_directory=str(build),
            extra_include_paths=includes,
            extra_cflags=["-O3", f"-std={standard}"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=[
                "-O3",
                f"-std={standard}",
                "-gencode=arch=compute_90a,code=sm_90a",
                "--expt-relaxed-constexpr",
                *NUMERICS_FLAGS,
                *extra_cuda_flags,
            ],
            verbose=os.environ.get(f"ISOEXEC_{upper}_SM90_BUILD_VERBOSE") == "1",
        )
