"""Detect the current accelerator architecture without creating a CUDA context when NVML is
available. Peer architecture agreement is checked by the toolchain handshake.
"""

from __future__ import annotations

# Reserved arch tag for hosts where no accelerator was detected. It never collides with a real
# accelerator key, so a caller that must have a real one rejects it rather than keying on it.
NON_ACCELERATOR_ARCH: str = "cpu"


def is_accelerator_arch(arch: str) -> bool:
    """True iff ``arch`` names a real accelerator, i.e. non-empty and not the sentinel.

    Arch-scoped lookup requires this: keying a bitwise gate table on the non-accelerator sentinel
    is a silent mis-key away from the real table.
    """
    return bool(arch) and arch != NON_ACCELERATOR_ARCH


def _capability_over_nvml_ctypes(index: int) -> tuple[int, int] | None:
    """Query compute capability through the driver library when pynvml is unavailable. Return None
    if NVML cannot provide a checked result.
    """
    import ctypes

    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None
        try:
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)) != 0:
                return None
            major, minor = ctypes.c_int(), ctypes.c_int()
            if lib.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major), ctypes.byref(minor)) != 0:
                return None
            return int(major.value), int(minor.value)
        finally:
            lib.nvmlShutdown()
    except Exception:
        return None


def _capability_without_cuda_init(torch) -> tuple[int, int] | None:
    """Read compute capability through NVML without creating a CUDA context. Resolve the physical
    device through torch to honor CUDA_VISIBLE_DEVICES.
    """
    try:
        from torch.cuda import _get_nvml_device_index
    except Exception:
        return None
    try:
        index = _get_nvml_device_index(0)
    except Exception:
        return None
    try:
        import pynvml
    except Exception:
        return _capability_over_nvml_ctypes(index)
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        return int(major), int(minor)
    except Exception:
        return _capability_over_nvml_ctypes(index)


def _arch_tag(major: int, minor: int) -> str:
    if (major, minor) == (9, 0):
        return "sm90"
    if major == 10:
        return "sm100"
    return f"sm{major}{minor}"


def detect_arch() -> str:
    """Return sm90, sm100, or the device capability tag; return NON_ACCELERATOR_ARCH when no CUDA
    device is available. Prefer NVML, falling back to torch capability detection, which may
    initialize CUDA.
    """
    try:
        import torch  # deferred: core stays importable in an environment without torch
    except Exception:
        return NON_ACCELERATOR_ARCH
    try:
        cuda_available = torch.cuda.is_available()
    except Exception:
        return NON_ACCELERATOR_ARCH
    if not cuda_available:
        return NON_ACCELERATOR_ARCH
    cc = _capability_without_cuda_init(torch)
    if cc is not None:
        return _arch_tag(*cc)
    # CUDA is available, so a capability-read failure is a detection bug: surface it, do not mis-key.
    return _arch_tag(*torch.cuda.get_device_capability())


# Capture architecture for dispatch; toolchain checks compare it between peers.
ARCH: str = detect_arch()

