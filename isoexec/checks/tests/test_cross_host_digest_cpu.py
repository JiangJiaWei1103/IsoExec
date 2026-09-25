"""L0 (CPU) -- the trainer table's own execution view, and that ``check_inputs`` admits it.

WHAT USED TO BE HERE, AND WHERE THE CLAIM LIVES NOW

Check 2's deliverable is that a trainer and an engine digest EQUAL. This file used to state it by
building the trainer's ``OpTable`` and the engine's and subtracting the two. There is no engine
table any more: an engine builds an ``isoexec.nn`` model and every op it runs is resolved by
``nn.place`` through the same family facade the table below reads, so the comparison is between a
table and a placed TREE and it is taken where both exist --
``runtimes/vllm/tests/test_nn_engine_tier_cpu.py`` and its SGLang twin, which subtract the two
compositions op for op and name the closed set that is allowed to differ.

What is left here is the half that was always about this table alone: that it folds to a view the
registry can answer for, at the tiny geometry, with no GPU touched (the callables are bound, never
called).
"""

from __future__ import annotations

import pytest

from isoexec.checks.execution import (
    check_inputs,
    execution_digest,
    execution_view,
)
from isoexec.core.registry_build import build_registry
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
    registry = build_registry()
    trainer = trainer_op_table(cfg)
    check_inputs(trainer, registry)
    assert trainer.op_ids(), "the trainer table binds no ops; there is nothing to digest"
    view = execution_view(trainer, registry)
    assert view, "the trainer table folded to no ops; there is nothing to state"
    precision = precision_for(cfg, "bf16_triton")
    assert execution_digest(trainer, precision, registry)


def test_the_trainer_binds_the_convolution_as_a_stage_of_its_own():
    """The asymmetry the twin classes see through, from the side that still has a table.

    An engine's GDN core reads the paged conv window and computes the convolution in kernel, so it
    OWNS ``conv.short`` and the row runs no standalone stage; a trainer's does not. That the two
    still name one convolution is asserted where both compositions exist
    (``runtimes/vllm/tests/test_nn_engine_tier_cpu.py::test_the_gdn_core_settles_the_convolution_it_computes``);
    what this states is the trainer's half, so a change to it is visible here.
    """
    cfg = tiny_configs()["tiny_moe"]
    trainer = trainer_op_table(cfg)
    assert "conv.short" in trainer
    assert trainer["moe.expert_mlp"].impl_id == "cuda_wgmma_v1"
    assert trainer["logprobs.lm_head_slice"].impl_id == "identity"
    registry = build_registry()
    view = execution_view(trainer, registry)
    conv_impl = trainer["conv.short"].impl_id
    expected = f"conv.short:{conv_impl}" if conv_impl == "sm90_cuda_v1" else "gdn.cpr"
    assert view["conv.short"] == {"twin_class": expected, "inputs": {}}
    assert view["moe.expert_mlp"]["twin_class"] == "moe.expert_mlp.sm90_wgmma_v1"
