"""CPU tests for the FSDP2 host's build-time refusals (no CUDA, no distributed).

Every case here is a refusal that must fire BEFORE the host touches a device: ``_build_fsdp2_model``
validates the host options first, so these tests can call it with placeholder arguments and still
observe the refusal (a check that fired late would raise something else here and fail the test).
"""

from __future__ import annotations

import pytest
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy

from ..host import (
    RECOMPUTE_SPAN,
    Fsdp2InstallError,
    _build_fsdp2_model,
    _check_mp_policy,
    _check_recompute_span,
)

MANAGED_BF16 = [
    ("lm.layers.0.mixer.q", torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))),
    ("lm.head.weight", torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))),
]
MANAGED_MIXED = MANAGED_BF16 + [("lm.final_norm.weight", torch.nn.Parameter(torch.zeros(2, dtype=torch.float32)))]


def test_recompute_span_pinned_at_one() -> None:
    assert RECOMPUTE_SPAN == 1
    assert _check_recompute_span(1) == 1


@pytest.mark.parametrize("span", [2, 4, 0, -1])
def test_check_recompute_span_refuses_anything_but_one(span: int) -> None:
    with pytest.raises(Fsdp2InstallError) as e:
        _check_recompute_span(span)
    assert "recompute_span" in str(e.value)
    assert "fully_shard unit" in str(e.value)


def test_build_refuses_recompute_span_gt_1_before_any_work() -> None:
    """``_build_fsdp2_model(..., recompute_span=2)`` refuses on the first statement.

    The placeholder ``cfg``/``device_mesh`` prove the refusal precedes the meta build AND the
    Placement build: if it did not, the failure would be an AttributeError on ``None``, not
    ``Fsdp2InstallError``.
    """
    with pytest.raises(Fsdp2InstallError) as e:
        # component_model=None is deliberate and is part of the claim: the refusal must precede
        # anything that reads the model.
        _build_fsdp2_model(
            None, None, None, leaves=8, weights=None, device=None, recompute_span=2, component_model=None
        )
    assert "recompute_span=2" in str(e.value)
    assert "PRE_BACKWARD" in str(e.value)


# -- F1: the mixed-precision rule ------------------------------------------------------------------


def test_mp_policy_default_is_admitted() -> None:
    _check_mp_policy(MixedPrecisionPolicy(), MANAGED_MIXED)


def test_mp_policy_refuses_output_dtype() -> None:
    with pytest.raises(Fsdp2InstallError) as e:
        _check_mp_policy(MixedPrecisionPolicy(output_dtype=torch.bfloat16), MANAGED_BF16)
    assert "output_dtype" in str(e.value)
    assert "forward output" in str(e.value)


def test_mp_policy_admits_reduce_dtype_unconditionally() -> None:
    """``reduce_dtype`` types the gradient reduce-scatter only -- the uncontracted backward tier."""
    _check_mp_policy(MixedPrecisionPolicy(reduce_dtype=torch.float32), MANAGED_MIXED)
    _check_mp_policy(MixedPrecisionPolicy(reduce_dtype=torch.bfloat16), MANAGED_MIXED)


def test_mp_policy_admits_param_dtype_when_equal_to_every_managed_param() -> None:
    """FSDP2 clamps such a ``param_dtype`` to None per parameter, so it casts nothing."""
    _check_mp_policy(MixedPrecisionPolicy(param_dtype=torch.bfloat16), MANAGED_BF16)


def test_mp_policy_refuses_param_dtype_that_would_cast() -> None:
    with pytest.raises(Fsdp2InstallError) as e:
        _check_mp_policy(MixedPrecisionPolicy(param_dtype=torch.bfloat16), MANAGED_MIXED)
    assert "param_dtype" in str(e.value)
    assert "lm.final_norm.weight" in str(e.value)
    with pytest.raises(Fsdp2InstallError):
        _check_mp_policy(MixedPrecisionPolicy(param_dtype=torch.float32), MANAGED_BF16)
