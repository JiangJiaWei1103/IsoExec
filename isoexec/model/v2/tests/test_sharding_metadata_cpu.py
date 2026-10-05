"""Owner-declared planning facts retain canonical identity without model path conventions."""

from dataclasses import replace

import pytest
import torch
from torch import nn

import isoexec.nn as inn
from isoexec.nn.moe import _Expert
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError, TensorPlanMetadata, col, expert, row


class ExpertHolder(nn.Module):
    """A new holder can state its semantics without adding a collector branch."""

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Parameter(torch.empty(8, 16, dtype=torch.bfloat16, device="meta"))
        self.metadata = TensorPlanMetadata(expert_id=3, num_experts=4, expert_axis=col())

    def tensor_axes(self):
        return {"project": expert()}

    def tensor_plan_metadata(self):
        return {"project": self.metadata}


def test_owner_facts_plan_arbitrary_paths_and_custom_expert_roles():
    model = nn.Module()
    model.add_module("unusual_attention", inn.Attention(hidden=16, heads=4, kv_heads=2, head_dim=4,
                                                        rope_theta=10000))
    model.add_module("unusual_state", inn.GDN(hidden=16, key_heads=2, value_heads=4,
                                              key_head_dim=4, value_head_dim=4, conv_kernel=4))
    model.add_module("routed", inn.MoE(hidden=16, num_experts=4, top_k=2, intermediate=8))
    model.add_module("custom", ExpertHolder())
    facts = tensor_plan_facts(model, inn.inventory(model))
    assert facts.row_kinds == {} and facts.expert_counts == {}
    assert facts.tensor_metadata["unusual_attention.k"].kind == "attn"
    assert facts.tensor_metadata["unusual_state.conv_w"].kind == "gdn"
    assert facts.tensor_metadata["routed.experts.3.down"].expert_axis == row()
    assert facts.tensor_metadata["custom.project"].expert_id == 3

    tp = Axis(4, 1)
    engine = facts.plan(replace(trivial_placement(side="engine"), tp=tp, etp=tp))
    assert engine["unusual_attention.k"].ranges == ((0, 4),)
    assert engine["unusual_state.q"].ranges == ((0, 4),)
    assert engine["custom.project"].local_shape == (2, 16)
    assert engine["routed.experts.3.down"].local_shape == (16, 2)
    ep = facts.plan(replace(trivial_placement(), ep=Axis(2, 1)))
    assert not ep["routed.experts.0.gate"].ep_local
    assert ep["routed.experts.3.down"].ep_local and ep["custom.project"].ep_local
    with pytest.raises(ShardError, match="below.*refuse"):
        facts.plan(replace(trivial_placement(), tp=tp, etp=tp))


def test_collector_keeps_alias_metadata_shape_and_dtype_validation():
    model = nn.Module()
    first, alias = ExpertHolder(), ExpertHolder()
    alias.project = first.project
    model.add_module("first", first)
    model.add_module("alias", alias)
    inventory = inn.inventory(model)
    facts = tensor_plan_facts(model, inventory)
    assert tuple(facts.table) == ("first.project",)
    assert tuple(facts.tensor_metadata) == ("first.project",)
    alias.metadata = replace(alias.metadata, expert_id=2)
    with pytest.raises(ShardError, match="incompatible component ownership"):
        tensor_plan_facts(model, inventory)
    alias.metadata = first.metadata
    alias.project = nn.Parameter(torch.empty_like(first.project))
    with pytest.raises(ShardError, match="not the same tensor"):
        tensor_plan_facts(model, inventory)
    first.project = alias.project = nn.Parameter(torch.empty(7, 16, dtype=torch.bfloat16, device="meta"))
    with pytest.raises(ShardError, match="shape/dtype"):
        tensor_plan_facts(model, inventory)
    first.project = alias.project = nn.Parameter(torch.empty(8, 16, dtype=torch.float32, device="meta"))
    with pytest.raises(ShardError, match="shape/dtype"):
        tensor_plan_facts(model, inventory)
    first.project = alias.project = nn.Parameter(torch.empty(8, 16, dtype=torch.bfloat16, device="meta"))
    first.metadata = TensorPlanMetadata()
    with pytest.raises(ShardError, match="explicit global id/count"):
        tensor_plan_facts(model, inventory)


def test_moe_validates_global_expert_ownership_before_pruning():
    model = nn.Module()
    mixture = inn.MoE(hidden=16, num_experts=4, top_k=2, intermediate=8)
    model.add_module("arbitrary_mixture", mixture)
    inventory = inn.inventory(model)
    owner = mixture.experts[2]
    assert isinstance(owner, _Expert)
    owner.expert_id = 1
    with pytest.raises(ShardError, match="conflicting global ownership"):
        tensor_plan_facts(model, inventory)
    owner.expert_id = 2
    del mixture.experts._modules["0"]
    with pytest.raises(ShardError, match="before pruning"):
        tensor_plan_facts(model, inventory)
