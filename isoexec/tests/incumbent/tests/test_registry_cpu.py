"""Historical proof declarations must preserve oracle comparisons without entering production."""

from dataclasses import replace

import pytest

from isoexec.checks.execution import Record, UnregisteredImpl, per_op_digests
from isoexec.core.registry_build import build_registry
from isoexec.tests.incumbent.registry import IMPLS, oracle_registry


def test_oracle_declarations_do_not_enter_the_production_registry():
    oracle = oracle_registry()
    production = build_registry()
    for spec in IMPLS:
        assert spec.impl_id in oracle.get_op(spec.op).impls
        assert not production.has_op(spec.op) or spec.impl_id not in production.get_op(spec.op).impls
    assert not production.get_op("moe.expert_mlp").impls["cuda_wgmma_v1"].twin_class
    assert oracle.get_op("moe.expert_mlp").impls["cuda_wgmma_v1"].twin_class


def test_historical_ep_expert_remains_an_oracle_twin_with_input_sensitivity():
    current = Record(
        "mlp", "moe.expert_mlp", "cuda_wgmma_v1", 1, "ops.moe_sm90",
        {"leaves": 8, "leaf_dtype": "bf16", "act": "silu"},
    )
    historical = replace(current, impl="cuda_wgmma_v1_ep_owner_a2a", provider="test_oracle")
    registry = oracle_registry()
    assert per_op_digests([current], registry) == per_op_digests([historical], registry)
    different = replace(historical, inputs={**historical.inputs, "leaves": 16})
    assert per_op_digests([current], registry) != per_op_digests([different], registry)
    with pytest.raises(UnregisteredImpl):
        per_op_digests([historical], build_registry())
