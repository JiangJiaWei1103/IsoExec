"""Published per-region GEMM precision policies, separate from model configuration. Wildcards
expand over the operation census; head outputs remain fp32, attention retains its KV dtype pin,
and routers are not quantized.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from isoexec.schema import ModelConfig, region_ids_used

# Default published variant: bf16 weights, no activation quantization and pinned
# non-split-K cuBLASLt on admitted shapes. Runtime overrides enter execution identity.
DEFAULT_VARIANT = "bf16_cublaslt"


class PrecisionError(ValueError):
    """A precision policy that cannot be resolved (ambiguous wildcards, unknown region)."""


class ActQuant(str, Enum):
    """Activation quantization. Closed by construction: a history-dependent scaling rule is not
    expressible here, which is the point -- it would not be reproducible across two hosts."""

    NONE = "none"
    BLOCK_1x128_E4M3 = "block_1x128_e4m3"
    BLOCK_1x32_MX = "block_1x32_mx"


@dataclass(frozen=True)
class WeightStore:
    """How the weights of a region are stored."""

    dtype: str = "bf16"


@dataclass(frozen=True)
class ForwardPrecision:
    """The precision policy of one region."""

    weights: WeightStore = WeightStore()
    act_quant: ActQuant = ActQuant.NONE
    gemm_impl: str = "triton_batch_invariant"  # a real registry id
    boundary_out_dtype: str = "bf16"


Precision = Mapping[str, ForwardPrecision]


def is_wildcard(key: str) -> bool:
    """Whether a precision key is a glob rather than an exact region id."""
    return any(ch in key for ch in "*?[")


def resolve_precision(precision: Precision, region: str) -> ForwardPrecision | None:
    """The entry that applies to ``region``: an exact key wins; else the LONGEST matching wildcard
    (most specific). Two distinct equally specific wildcards refuse as ambiguous."""
    if region in precision:
        return precision[region]
    matches = [k for k in precision if is_wildcard(k) and fnmatch.fnmatchcase(region, k)]
    if not matches:
        return None
    matches.sort(key=lambda k: (-len(k), k))
    if len(matches) > 1 and len(matches[0]) == len(matches[1]) and precision[matches[0]] != precision[matches[1]]:
        raise PrecisionError(
            f"precision: region {region!r} is matched by equally specific wildcards {matches[0]!r} and "
            f"{matches[1]!r} with different policies"
        )
    return precision[matches[0]]


def expand_precision(precision: Precision, cfg: ModelConfig) -> dict[str, ForwardPrecision]:
    """Materialize ``precision`` over the census of ``cfg``: every region the model executes gets its
    resolved entry; exact keys for regions outside the census are kept (explicit data is never
    dropped); wildcard keys are removed. Idempotent."""
    out: dict[str, ForwardPrecision] = {k: v for k, v in precision.items() if not is_wildcard(k)}
    if not any(is_wildcard(k) for k in precision):
        return out
    for region in sorted(region_ids_used(cfg)):
        resolved = resolve_precision(precision, region)
        if resolved is not None:
            out[region] = resolved
    return out


__all__ = [
    "DEFAULT_VARIANT",
    "PrecisionError",
    "ActQuant",
    "WeightStore",
    "ForwardPrecision",
    "Precision",
    "is_wildcard",
    "resolve_precision",
    "expand_precision",
]
