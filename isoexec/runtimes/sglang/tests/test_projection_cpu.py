"""TP-aware SGLang constructor projection from ModelContract, without a live model."""

import sys
from types import MappingProxyType

import pytest

from isoexec.frontend.contract.contract import ModelContract
from isoexec.ops.attention.facts import GQAOpFacts, MLAOpFacts
from isoexec.runtimes.errors import ProjectionError
from isoexec.runtimes.sglang.projection import gqa_constructor_kwargs, mla_constructor_kwargs
from isoexec.schema import col, replicated
from isoexec.state.contract import StateDecl, StateRef, StateSpec

MODULE_PATH = "layers.0.attention"
GQA_OP_ID = "attention.core.gqa"
MLA_OP_ID = "attention.core.mla"
GQA_FACTS = GQAOpFacts(8, 2, 4, 4, 0.37)
MLA_FACTS = MLAOpFacts(16, 32, 8, 0.29)


def gqa_contract(*, op_id=GQA_OP_ID, facts=GQA_FACTS, include_facts=True):
    specs = (
        StateSpec("k", (2, 4), "bf16", col(dim=0), "per_token", 1, "full_history"),
        StateSpec("v", (2, 4), "bf16", col(dim=0), "per_token", 1, "full_history"),
    )
    return ModelContract(
        state_decls=(StateDecl(MODULE_PATH, specs),),
        state_refs=(StateRef(MODULE_PATH, op_id, MODULE_PATH),),
        op_facts=MappingProxyType({MODULE_PATH: facts} if include_facts else {}),
    )


def mla_contract(*, op_id=MLA_OP_ID, facts=MLA_FACTS, include_facts=True):
    specs = (StateSpec("kv_latent", (40,), "bf16", replicated(), "per_token", 1, "full_history"),)
    return ModelContract(
        state_decls=(StateDecl(MODULE_PATH, specs),),
        state_refs=(StateRef(MODULE_PATH, op_id, MODULE_PATH),),
        op_facts=MappingProxyType({MODULE_PATH: facts} if include_facts else {}),
    )


@pytest.mark.parametrize("tp,num_heads,num_kv_heads", [(1, 8, 2), (2, 4, 1), (4, 2, 1), (8, 1, 1)])
def test_sglang_gqa_projection_applies_production_tp_sharding(tp, num_heads, num_kv_heads):
    assert gqa_constructor_kwargs(gqa_contract(), MODULE_PATH, tp=tp) == {
        "num_heads": num_heads,
        "head_dim": 4,
        "scaling": 0.37,
        "num_kv_heads": num_kv_heads,
        "v_head_dim": 4,
    }


@pytest.mark.parametrize("tp,num_heads", [(1, 16), (2, 8), (4, 4), (8, 2), (16, 1)])
def test_sglang_mla_projection_applies_production_tp_sharding(tp, num_heads):
    assert mla_constructor_kwargs(mla_contract(), MODULE_PATH, tp=tp) == {
        "num_heads": num_heads,
        "head_dim": 40,
        "scaling": 0.29,
        "num_kv_heads": 1,
        "v_head_dim": 32,
    }


@pytest.mark.parametrize(
    "project,contract", [(gqa_constructor_kwargs, gqa_contract), (mla_constructor_kwargs, mla_contract)]
)
def test_sglang_projection_refuses_missing_facts_instead_of_falling_back(project, contract):
    with pytest.raises(ProjectionError, match="missing .* op facts"):
        project(contract(include_facts=False), MODULE_PATH, tp=1)


@pytest.mark.parametrize(
    "project,contract", [(gqa_constructor_kwargs, gqa_contract), (mla_constructor_kwargs, mla_contract)]
)
def test_sglang_projection_refuses_a_state_ref_for_the_wrong_op(project, contract):
    wrong_op = MLA_OP_ID if project is gqa_constructor_kwargs else GQA_OP_ID
    with pytest.raises(ProjectionError, match="expected op_id"):
        project(contract(op_id=wrong_op), MODULE_PATH, tp=1)


@pytest.mark.parametrize(
    "project,contract", [(gqa_constructor_kwargs, gqa_contract), (mla_constructor_kwargs, mla_contract)]
)
def test_sglang_projection_refuses_tp_that_cannot_shard_query_heads(project, contract):
    with pytest.raises(ProjectionError, match="tp"):
        project(contract(), MODULE_PATH, tp=3)


def test_sglang_projection_imports_no_sglang_package():
    assert "sglang" not in sys.modules
    assert not any(name.startswith("sglang.") for name in sys.modules)
