"""Build the SM90 conv extension lazily with PyTorch's CUDA C++ loader (no build on import)."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch

_BUILD_LOCK = Lock()
SOURCES = ("bindings.cpp", "conv_fwd.cu", "conv_bwd.cu")


@lru_cache(None)
def extension():
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    src = Path(__file__).resolve().parent / "csrc"
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    build = Path(
        os.environ.get(
            "ISOEXEC_CONV_SM90_BUILD_DIR", f"/mnt/local_storage/isoexec-conv-logprobs-sm90/build/conv-{tag}"
        )
    )
    build.mkdir(parents=True, exist_ok=True)
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"
    cccl = Path(CUDA_HOME or "/usr/local/cuda") / "include" / "cccl"
    with _BUILD_LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "9.0a"}):
        return load(
            name="isoexec_conv_sm90_cuda",
            sources=[str(src / f) for f in SOURCES],
            build_directory=str(build),
            extra_include_paths=[str(cccl)] if cccl.is_dir() else [],
            extra_cflags=["-O3", f"-std={standard}"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=[
                "-O3",
                f"-std={standard}",
                "-gencode=arch=compute_90a,code=sm_90a",
                "--expt-relaxed-constexpr",
                "--ftz=false",
                "--fmad=false",
                "-lineinfo",
                "-Xptxas=-v,-warn-spills",
            ],
            verbose=os.environ.get("ISOEXEC_CONV_SM90_BUILD_VERBOSE") == "1",
        )
