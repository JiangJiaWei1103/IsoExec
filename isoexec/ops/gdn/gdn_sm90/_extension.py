"""Build the SM90 GDN extension lazily with PyTorch's CUDA C++ loader."""

from functools import lru_cache

from isoexec.ops.build_cache import DIAGNOSTIC_FLAGS, build_sm90_extension

SOURCES = ("bindings.cpp", "prep.cu", "recur.cu", "decode.cu")


@lru_cache(None)
def extension():
    """The loaded ``isoexec_gdn_sm90_cuda`` module; compiled on the first call, never on import."""
    return build_sm90_extension(
        "gdn",
        __file__,
        SOURCES,
        include_cccl=True,
        extra_cuda_flags=DIAGNOSTIC_FLAGS,
    )
