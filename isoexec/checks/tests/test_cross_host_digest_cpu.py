"""Validate the incumbent trainer table’s execution view without launching kernels."""

from __future__ import annotations

import pytest

from isoexec.tests.incumbent.checks import (
    check_inputs,
    execution_digest,
    execution_view,
)
from isoexec.tests.incumbent.registry import oracle_registry
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.models.qwen3_5_35b_a3b.config import (
    precision_for,
)
from isoexec.tests.incumbent.trainer_table import trainer_op_table
@pytest.fixture(autouse=True)
def _no_sm90_norm(monkeypatch):
    """The oracle track's synthetic fixtures have a 32-wide GDN value head, which norms_sm90 has no
    kernel for and REFUSES; every other family the arch selects is exercised here as it ships."""
    from isoexec.ops import _dispatch

    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, _dispatch.ARCH, None)


@pytest.mark.parametrize("model", ["tiny_moe", "tiny_dense"])
def test_the_trainer_table_folds_to_a_view_the_registry_answers_for(model):
    cfg = tiny_configs()[model]
    registry = oracle_registry()
    trainer = trainer_op_table(cfg)
    check_inputs(trainer, registry)
    assert trainer.op_ids(), "the trainer table binds no ops; there is nothing to digest"
    view = execution_view(trainer, registry)
    assert view, "the trainer table folded to no ops; there is nothing to state"
    precision = precision_for(cfg, "bf16_triton")
    assert execution_digest(trainer, precision, registry)


def test_the_trainer_binds_the_convolution_as_a_stage_of_its_own():
    """Trainer convolution is standalone; engine GDN owns it as a fused stage."""
    cfg = tiny_configs()["tiny_moe"]
    trainer = trainer_op_table(cfg)
    assert "conv.short" in trainer
    assert trainer["moe.expert_mlp"].impl_id == "cuda_wgmma_v1"
    assert trainer["logprobs.lm_head_slice"].impl_id == "identity"
    registry = oracle_registry()
    view = execution_view(trainer, registry)
    conv_impl = trainer["conv.short"].impl_id
    expected = f"conv.short:{conv_impl}" if conv_impl == "sm90_cuda_v1" else "gdn.cpr"
    assert view["conv.short"] == {"twin_class": expected, "inputs": {}}
    assert view["moe.expert_mlp"]["twin_class"] == "moe.expert_mlp.sm90_wgmma_v1"
