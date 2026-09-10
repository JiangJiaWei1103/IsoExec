"""HardwareTarget: architecture as a first-class dimension of a composition.

Kernel bit patterns are arch-specific, so an implementation's identity is ``impl@version x arch``:
``arch`` is folded into the manifest hash, every recorded signature is arch-scoped, and the
weight-sync handshake refuses trainer-arch != engine-arch. Detection is CPU-safe and falls back to
the ``NON_ACCELERATOR_ARCH`` sentinel, which ``Manifest.hash`` rejects rather than mis-key on.
"""

from __future__ import annotations

from dataclasses import dataclass

# Reserved arch tag for hosts where no accelerator was detected. It never collides with a real
# accelerator key, and the manifest-hash boundary rejects it instead of accepting it as a key.
NON_ACCELERATOR_ARCH: str = "cpu"


def is_accelerator_arch(arch: str) -> bool:
    """True iff ``arch`` names a real accelerator, i.e. non-empty and not the sentinel.

    Manifest hashing requires this: keying a bitwise gate table on the non-accelerator sentinel is
    a silent mis-key away from the real table.
    """
    return bool(arch) and arch != NON_ACCELERATOR_ARCH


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
    """
    try:
        import pynvml
        from torch.cuda import _get_nvml_device_index
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(_get_nvml_device_index(0))
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        return int(major), int(minor)
    except Exception:
        return None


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
    capability propagates instead of collapsing to the sentinel, which would otherwise be baked
    into a manifest hash.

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


# Resolved once at import; the manifest folds this constant into its hash.
ARCH: str = detect_arch()


class ArchMismatchError(RuntimeError):
    """Raised when trainer-arch != engine-arch: a heterogeneous deployment refuses to run."""


@dataclass(frozen=True)
class HardwareTarget:
    """The arch dimension of a composition; two targets are equal iff their arch tags are equal."""

    arch: str

    @classmethod
    def current(cls) -> "HardwareTarget":
        return cls(arch=ARCH)

    def supports(self, supported_archs) -> bool:
        return self.arch in set(supported_archs)

    def assert_homogeneous(self, other_arch: str) -> None:
        """Assert the other runtime runs the same arch. A mismatch is refuse-to-run, never a warning."""
        if self.arch != other_arch:
            raise ArchMismatchError(
                f"arch handshake failed: this side is {self.arch!r}, other side is "
                f"{other_arch!r}. IsoExec requires trainer-arch == engine-arch; no cross-arch "
                f"bitwise claim is ever made."
            )


def assert_homogeneous(arch_a: str, arch_b: str) -> None:
    """Free-function form of the handshake assert, for call sites holding two bare tags."""
    if arch_a != arch_b:
        raise ArchMismatchError(f"arch handshake failed: {arch_a!r} != {arch_b!r}.")
