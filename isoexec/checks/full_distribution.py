"""Bit-exact comparison for SkyRL's trainer and engine full-logprob rows.

SkyRL owns row transport and response-token alignment. IsoExec owns the numerical
producers and compares each aligned CPU ``float32[V]`` pair without tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import Refusal

_U32_MASK = (1 << 32) - 1
_U32_SIGN = 1 << 31


class FullDistributionRefusal(Refusal):
    """The full-distribution evidence is invalid or divergent."""


@dataclass(frozen=True)
class FullDistributionMismatch:
    """Diagnostic for one unequal row; equality itself is decided only by bit views."""

    first_token: int
    trainer_value: float
    engine_value: float
    trainer_u32: int
    engine_u32: int
    mismatch_count: int
    diagnostic_ulp_distance: int


def _validate_row(row: torch.Tensor, *, field: str) -> None:
    if not isinstance(row, torch.Tensor):
        raise FullDistributionRefusal(f"{field}.type={type(row).__name__}; expected torch.Tensor")
    if row.dtype is not torch.float32:
        raise FullDistributionRefusal(f"{field}.dtype={row.dtype}; expected torch.float32 with no conversion")
    if row.ndim != 1 or row.numel() == 0:
        raise FullDistributionRefusal(f"{field}.shape={tuple(row.shape)}; expected a non-empty [V] row")
    if not row.is_contiguous():
        raise FullDistributionRefusal(f"{field}.contiguous=False; the producer must supply a contiguous [V] row")
    if row.device.type != "cpu":
        raise FullDistributionRefusal(f"{field}.device={row.device}; comparison artifacts must be on CPU")
    if not bool(torch.isfinite(row).all().item()):
        raise FullDistributionRefusal(f"{field}.finite=False; full comparison refuses NaN and infinity")


def _u32(value: torch.Tensor) -> int:
    return int(value.item()) & _U32_MASK


def _ordered_u32(bits: int) -> int:
    """Map IEEE-754 bits to an integer order used only for ULP diagnostics."""

    return (~bits & _U32_MASK) if bits & _U32_SIGN else bits | _U32_SIGN


def compare_full_distribution(
    trainer: torch.Tensor,
    engine: torch.Tensor,
) -> FullDistributionMismatch | None:
    """Compare two owned ``[V]`` fp32 rows by every raw bit.

    ``None`` is the exact-match result. A non-``None`` record is diagnostic
    evidence; no tolerance or ULP threshold can turn it into a pass.
    """

    _validate_row(trainer, field="full_distribution.trainer")
    _validate_row(engine, field="full_distribution.engine")
    if trainer.shape != engine.shape:
        raise FullDistributionRefusal(
            f"full_distribution.shape: trainer={tuple(trainer.shape)} engine={tuple(engine.shape)}; "
            "both must be the same [V]"
        )

    trainer_bits = trainer.view(torch.int32)
    engine_bits = engine.view(torch.int32)
    if torch.equal(trainer_bits, engine_bits):
        return None

    unequal = trainer_bits != engine_bits
    first = int(torch.nonzero(unequal, as_tuple=False)[0, 0].item())
    trainer_u32 = _u32(trainer_bits[first])
    engine_u32 = _u32(engine_bits[first])
    return FullDistributionMismatch(
        first_token=first,
        trainer_value=float(trainer[first].item()),
        engine_value=float(engine[first].item()),
        trainer_u32=trainer_u32,
        engine_u32=engine_u32,
        mismatch_count=int(unequal.sum().item()),
        diagnostic_ulp_distance=abs(_ordered_u32(trainer_u32) - _ordered_u32(engine_u32)),
    )


__all__ = [
    "FullDistributionMismatch",
    "FullDistributionRefusal",
    "compare_full_distribution",
]
