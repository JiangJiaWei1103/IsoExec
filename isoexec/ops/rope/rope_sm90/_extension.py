"""Build the SM90 rope extension lazily with PyTorch's CUDA C++ loader.

FMA contraction and FTZ are disabled for the whole translation unit: the numerical contract
(README.md) spells every rounding explicitly and must not be rewritten by the compiler.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from isoexec.ops.build_cache import sm90_build_dir

_BUILD_LOCK = Lock()
SOURCES = ("bindings.cpp", "rope.cu", "qknorm.cu")


@lru_cache(None)
def extension():
    import torch
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent / "csrc"
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    build = sm90_build_dir("ISOEXEC_ROPE_SM90_BUILD_DIR", "rope-sm90", tag, src)
    build.mkdir(parents=True, exist_ok=True)
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"
    with _BUILD_LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "9.0a"}):
        return load(
            name="isoexec_rope_sm90_cuda",
            sources=[str(src / f) for f in SOURCES],
            build_directory=str(build),
            extra_cflags=["-O3", f"-std={standard}"],
            extra_cuda_cflags=[
                "-O3",
                f"-std={standard}",
                "-gencode=arch=compute_90a,code=sm_90a",
                "--expt-relaxed-constexpr",
                "--ftz=false",
                "--fmad=false",
            ],
            verbose=os.environ.get("ISOEXEC_ROPE_SM90_BUILD_VERBOSE") == "1",
        )
