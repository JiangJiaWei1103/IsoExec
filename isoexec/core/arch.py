"""Which accelerator this process is running on, detected once and named as a string.

Kernel bit patterns are arch-specific, so an implementation's identity is ``impl@version x arch``:
``ImplSpec.supported_archs`` scopes every declaration to the archs its bits were proved on, and the
resolver refuses an op whose selected package does not name the live arch.

ARCH HOMOGENEITY IS ENFORCED IN ``checks/toolchain.py`` AND NOWHERE HERE. ``toolchain_fingerprint``
puts :func:`detect_arch`'s answer in the handshake message under ``"arch"``, ``COMPARED`` names that
field, and ``check_toolchain`` refuses any field on which the two sides disagree. This module used
to carry its own ``HardwareTarget.assert_homogeneous``, which read well and had no callers: the
refusal a reader was looking for was always the peer comparison, never a local assert. Stating it
once, where the two sides actually meet, is the whole reason that code is gone.

Detection is CPU-safe and falls back to the :data:`NON_ACCELERATOR_ARCH` sentinel. A caller that
needs a real accelerator rejects the sentinel through :func:`is_accelerator_arch` rather than
keying anything on it.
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
    """``(major, minor)`` read straight out of ``libnvidia-ml.so.1``, or ``None`` if it cannot say.

    The same three NVML calls :func:`_capability_without_cuda_init` makes through ``pynvml``, made
    through ``ctypes`` instead, because ``pynvml`` is a SEPARATE wheel and the driver library is
    not: a host can have every NVIDIA driver component and still not have the Python binding
    installed. That is not a hypothetical -- it is this fleet's runtime venv, where the missing
    binding silently dropped ``detect_arch`` onto the ``get_device_capability()`` fallback below and
    put a CUDA context in every process that imports this package, which is exactly the hazard the
    NVML read exists to avoid and which no test could see with the GPUs hidden.

    torch reaches for the driver the same way for the same reason (``torch.cuda._raw_device_count_nvml``
    loads ``libnvidia-ml.so.1`` by ctypes), so this adds no dependency the environment did not
    already have. Every call is return-code checked and the whole thing is wrapped: an NVML that
    answers differently than it did on the vendored binding must fall through to the torch path
    rather than guess, because this value scopes every impl declaration and rides the handshake.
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
    """``(major, minor)`` for the current device, read over NVML, or ``None`` if NVML cannot say.

    WHY NOT ``torch.cuda.get_device_capability()``: it goes through ``_lazy_init`` and creates a CUDA
    CONTEXT on the calling process. ``ARCH`` below is resolved at IMPORT of this package, and this
    package is imported by the vLLM general plugin -- so the plain capability read made
    ``register_plugin()`` initialize CUDA in every vLLM process before vLLM had chosen the
    worker's device. vLLM's own reason for offering string model registration is exactly that hazard
    (``models/registry.py:985-987``: "avoid initializing CUDA when importing the model ... `Cannot
    re-initialize CUDA in forked subprocess`"), and design 00 section 3.0 states it as a requirement.

    NVML answers the same question out of the driver, with no context:
    ``torch.cuda._get_nvml_device_index`` applies ``CUDA_VISIBLE_DEVICES`` so the NVML index matches
    the torch device ordinal, and ``nvmlDeviceGetCudaComputeCapability`` returns the same pair
    ``get_device_capability()`` would. Verified on this node: ``(9, 0)`` from both, and
    ``torch.cuda.is_initialized()`` still False after the NVML read.

    The ``pynvml`` binding is optional and :func:`_capability_over_nvml_ctypes` is the same three
    calls without it. The DEVICE INDEX is not optional and is taken from torch either way: NVML
    indexes physical devices and ``CUDA_VISIBLE_DEVICES`` may reorder or restrict them, so reading
    NVML index 0 directly would name a different GPU than ordinal 0 on a host that sets it --
    which, on a mixed-arch node, is a wrong arch in the handshake message rather than a failure.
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
    """Return the current CUDA compute arch as a short tag.

    (9, 0) -> "sm90"; (10, x) -> "sm100"; (M, N) -> "sm{M}{N}"; no torch or no visible CUDA
    device -> NON_ACCELERATOR_ARCH. Once CUDA reports itself available a failure to read the device
    capability propagates instead of collapsing to the sentinel, which would otherwise be reported
    as this host's arch.

    The capability is read over NVML first (see ``_capability_without_cuda_init``) so that importing
    this package does not create a CUDA context. ``torch.cuda.is_available()`` and ``device_count()``
    do not initialize CUDA (measured); only the capability read did. The torch path stays as the
    fallback for a host without NVML -- there the arch is still correct, it just costs a context.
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


#: Resolved once at import. ``ops/_dispatch.py`` selects an arch package against it, and
#: ``checks/toolchain.py`` puts :func:`detect_arch`'s answer in the handshake message under
#: ``"arch"``, where ``COMPARED`` makes a mismatch between the two sides a refusal.
ARCH: str = detect_arch()

