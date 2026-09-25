"""Precision policy: what a region's GEMM stores, quantizes and rounds to.

Precision is NOT part of the model. It is a published VARIANT a model folder ships beside the
config (``profile.precision_variants``), chosen by name in a ``RunConfig`` and materialized into the
pins of the contract's composition entries. The v3 config carried it as
``ModelConfig.precision``, which made the same model with two precision variants two different
configs with two different semantic digests; here it is a separate mapping the contract build
carries in its own context, and only the ``numerical_policy`` identity folds it in.

A policy is keyed by region id (whatever ``schema/kinds.py``'s fold emits) and a key may be a
wildcard, which
``expand_precision`` materializes over the census -- so a variant can say ``"norms.*"`` once instead
of naming five regions that must then be kept in step with the fold.

FROZEN regions (design A36): ``logprobs.head`` has ``boundary_out_dtype`` fp32; ``attention.core.*``
carries the kv_dtype pin; router regions are never quantized.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from ..schema import ModelConfig, region_ids_used

#: The variant every shipped recipe, gate and bench runs: bf16 weights, no activation quantization,
#: the pinned non-split-K cuBLASLt provider on the admitted shapes. Named here rather than in five
#: hosts so "which precision is this deployment" has one answer; ``trainer.isoexec.precision``
#: overrides it and the execution digest refuses a pair that disagrees.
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
    """The precision policy of ONE region."""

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
