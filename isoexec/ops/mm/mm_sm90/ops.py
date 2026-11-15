"""A dense MLP's gate and up GEMMs for at most 256 token rows, as one SM90 launch.

``gate_out[M,N] = x[M,K] @ gate[N,K].T`` and ``up_out[M,N] = x[M,K] @ up[N,K].T``, BF16 in and out. Per output
element the kernel issues wgmma k16 atoms in ascending K order from a +0 FP32 accumulator, with no split K, and
rounds once to BF16: the arithmetic of the vendored Triton kernel (``mm_batch_invariant.matmul_kernel_persistent``)
on Hopper. ``tests/test_fc1_gate_up_gpu.py`` compares raw bits against that kernel.

Why a second kernel for the same arithmetic. The Triton kernel reads the whole weight once per row tile, and the
two projections are two launches. Here a CTA holds every token row, so a weight tile is read once, and gate and up
share one launch and one copy of ``x`` per CTA. Measured on H200 for K = 5120, N = 4352 (27B at TP 4), per weight:
29.6 us against 45.0 us at M = 219, 24.0 against 33.1 at M = 176, 15.7 against 32.2 at M = 64. A single weight per
launch is slower than the Triton kernel (47-49 us against 34-40), which is why this serves the gate/up pair only.

Forward only: it rejects differentiable calls rather than discarding gradients.
"""

from __future__ import annotations

import functools

import torch

from isoexec.core.arch import device_capability

from ._extension import extension

#: Weight channels per CTA the extension is built for (``csrc/hopper.cuh`` spells one WGMMA per width).
CHANNELS = (40, 72, 104, 136)
#: One CTA holds every token row in at most four warpgroups of 64.
MAX_ROWS = 256


@functools.lru_cache(maxsize=None)
def _tile_channels(n: int, index: int) -> int | None:
    sms = torch.cuda.get_device_properties(index).multi_processor_count
    return next((width for width in CHANNELS if 2 * -(-n // width) <= sms), None)


def tile_channels(n: int, device: torch.device) -> int | None:
    """The narrowest built width whose ``2 * ceil(n / width)`` CTAs fit the device's SMs in one round.

    More CTAs than SMs run as two rounds, which doubles the launch; a width this returns ``None`` for is not served.
    """
    return _tile_channels(n, torch.cuda.current_device() if device.index is None else device.index)


def serves(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Whether :func:`fc1_gate_up` accepts this call; a caller keeps its own GEMM for the rest.

    Called once per MLP forward on an eager prefill, so it is straight-line and the row count, the reason
    most calls are refused, is looked at first.
    """
    if x.ndim != 2 or not 1 <= x.size(0) <= MAX_ROWS or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    k = x.size(1)
    if gate.shape != up.shape or gate.ndim != 2 or gate.size(1) != k or k < 64 or k % 64:
        return False
    if gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16 or gate.device != x.device or up.device != x.device:
        return False
    if not (x.is_contiguous() and gate.is_contiguous() and up.is_contiguous()):
        return False
    if x.data_ptr() % 16 or gate.data_ptr() % 16 or up.data_ptr() % 16:
        return False
    if torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad or up.requires_grad):
        return False
    return device_capability(x.device) == (9, 0) and tile_channels(gate.size(0), x.device) is not None


def launch(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x @ gate.T, x @ up.T)`` for a call :func:`serves` has just accepted; it is not checked again."""
    gate_out = torch.empty((x.size(0), gate.size(0)), dtype=x.dtype, device=x.device)
    up_out = torch.empty_like(gate_out)
    extension().fc1_gate_up(x, gate, up, gate_out, up_out, tile_channels(gate.size(0), x.device))
    return gate_out, up_out


def fc1_gate_up(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x @ gate.T, x @ up.T)``; raises for a call :func:`serves` refuses."""
    if not all(isinstance(t, torch.Tensor) for t in (x, gate, up)) or not serves(x, gate, up):
        raise ValueError(
            "mm_sm90.fc1_gate_up serves contiguous 16-byte-aligned BF16 CUDA tensors on one SM90 device without "
            f"gradients: x [1..{MAX_ROWS}, K], gate and up [N, K] with K a multiple of 64 and N within the built "
            "widths"
        )
    return launch(x, gate, up)


__all__ = ["CHANNELS", "MAX_ROWS", "extension", "fc1_gate_up", "launch", "serves", "tile_channels"]
