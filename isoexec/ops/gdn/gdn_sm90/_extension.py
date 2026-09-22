"""Build the SM90 GDN extension lazily with PyTorch's CUDA C++ loader.

The compiler profile is part of the arithmetic identity (README "Numerical contract"): every kernel of the
family is compiled in one translation-unit set with sm_90a, FMA contraction off and FTZ off.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from isoexec.ops.build_cache import sm90_build_dir

_BUILD_LOCK = Lock()
SOURCES = ("bindings.cpp", "prep.cu", "recur.cu", "decode.cu")
PROFILE = ("-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "--ftz=false", "--fmad=false")


@lru_cache(None)
def extension():
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    src = Path(__file__).resolve().parent / "csrc"
    tag = f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}"
    build = sm90_build_dir("ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", tag, src)
    build.mkdir(parents=True, exist_ok=True)
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    standard = "c++20" if version >= (2, 11) else "c++17"
    cccl = Path(CUDA_HOME or "/usr/local/cuda") / "include" / "cccl"
    verbose = os.environ.get("ISOEXEC_GDN_SM90_BUILD_VERBOSE") == "1"
    with _BUILD_LOCK, patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": "9.0a"}):
        return load(
            name="isoexec_gdn_sm90_cuda",
            sources=[str(src / f) for f in SOURCES],
            build_directory=str(build),
            extra_include_paths=[str(cccl)] if cccl.is_dir() else [],
            extra_cflags=["-O3", f"-std={standard}"],
            extra_ldflags=["-lcuda"],
            extra_cuda_cflags=["-O3", f"-std={standard}", *PROFILE, "-lineinfo"]
            + (["-Xptxas=-v,-warn-spills"] if verbose else []),
            verbose=verbose,
        )
