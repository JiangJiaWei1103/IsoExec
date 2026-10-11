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


# Preserve subnormals and separate multiply/add rounding across both architectures.
NUMERICS_FLAGS = ("--ftz=false", "--fmad=false")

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
    """Build and load sources from the caller's sibling csrc directory with the shared SM90 profile."""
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


_SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".inl"})
arch_build_dir = sm90_build_dir


CUTLASS_CANDIDATES = (
    str(Path(__file__).resolve().parents[2] / "third_party" / "cutlass" / "include"),
    "/usr/local/include",
)


def cutlass_include(family: str = "") -> Path | None:
    """The CUTLASS include root for an SM100 build, or ``None`` when no checkout is present."""
    overrides = [f"ISOEXEC_{family.upper()}_SM100_CUTLASS", "ISOEXEC_SM100_CUTLASS"] if family else [
        "ISOEXEC_SM100_CUTLASS"
    ]
    for name in overrides:
        configured = os.environ.get(name)
        if configured:
            path = Path(configured).expanduser()
            if not (path / "cutlass" / "version.h").is_file():
                raise RuntimeError(
                    f"{name}={configured!r} does not hold a CUTLASS include tree "
                    f"(no cutlass/version.h under it); point it at <cutlass>/include"
                )
            return path
    for candidate in CUTLASS_CANDIDATES:
        path = Path(candidate)
        if (path / "cutlass" / "version.h").is_file():
            return path
    return None


def cutlass_identity(family: str = "") -> str:
    """``cutlass-<major>.<minor>.<patch>@<path>`` for the resolved checkout, or ``cutlass-absent``."""
    include = cutlass_include(family)
    if include is None:
        return "cutlass-absent"
    fields = {}
    for line in (include / "cutlass" / "version.h").read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "#define" and parts[1].startswith("CUTLASS_"):
            fields[parts[1]] = parts[2]
    version = ".".join(fields.get(f"CUTLASS_{k}", "?") for k in ("MAJOR", "MINOR", "PATCH"))
    return f"cutlass-{version}@{include}"


def sm100_cuda_flags(standard: str = "c++20", extra: Sequence[str] = ()) -> tuple[str, ...]:
    """The SM100 nvcc arithmetic profile, in the order it reaches the command line."""
    return (
        "-O3",
        f"-std={standard}",
        "-gencode=arch=compute_100a,code=sm_100a",
        "--expt-relaxed-constexpr",
        *NUMERICS_FLAGS,
        *extra,
    )


def sm100_profile_digest(family: str, source: Path, *, extra_cuda_flags: Sequence[str] = ()) -> str:
    """Identity of one SM100 build: the flag profile, the CUTLASS headers and the kernel sources."""
    digest = hashlib.sha256()
    digest.update(" ".join(sm100_cuda_flags(extra=extra_cuda_flags)).encode())
    digest.update(cutlass_identity(family).encode())
    for path in sorted(Path(source).resolve().rglob("*")):
        if path.is_file() and path.suffix in _SOURCE_SUFFIXES:
            digest.update(os.fsencode(path.name))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def build_sm100_extension(
    family: str,
    module_file: str,
    sources: Sequence[str],
    *,
    include_csrc: bool = False,
    include_cccl: bool = False,
    include_cutlass: bool = False,
    extra_cuda_flags: Sequence[str] = (),
):
    """Build and load sources from the caller's sibling ``csrc`` directory with the SM100 profile."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    upper = family.upper()
    src = Path(module_file).resolve().parent / "csrc"
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    build = arch_build_dir(f"ISOEXEC_{upper}_SM100_BUILD_DIR", f"{family}-sm100", tag, src)
    build.mkdir(parents=True, exist_ok=True)
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"

    includes = []
    if include_csrc:
        includes.append(str(src))
    if include_cccl:
        cccl = Path(CUDA_HOME or "/usr/local/cuda") / "include" / "cccl"
        if cccl.is_dir():
            includes.append(str(cccl))
    if include_cutlass:
        cutlass = cutlass_include(family)
        if cutlass is None:
            raise RuntimeError(
                f"ops/{family} asked for CUTLASS headers and none were found (searched "
                f"{list(CUTLASS_CANDIDATES)}); set ISOEXEC_{upper}_SM100_CUTLASS or "
                f"ISOEXEC_SM100_CUTLASS to a <cutlass>/include directory"
            )
        includes += [str(cutlass), str(cutlass.parent / "tools" / "util" / "include")]

    with _BUILD_LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "10.0a"}):
        return load(
            name=f"isoexec_{family}_sm100_cuda",
            sources=[str(src / f) for f in sources],
            build_directory=str(build),
            extra_include_paths=[p for p in includes if Path(p).is_dir()],
            extra_cflags=["-O3", f"-std={standard}"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=list(sm100_cuda_flags(standard, extra_cuda_flags)),
            verbose=os.environ.get(f"ISOEXEC_{upper}_SM100_BUILD_VERBOSE") == "1",
        )


load_sm100_extension = build_sm100_extension
