"""L0 (CPU) -- the deliverable of check 2: the trainer's table and the engine's table digest EQUAL.

This is the whole claim in one assertion. The two tables are built by different hosts, bind
different callables, fuse different stages and (under EP) bind different members of the expert and
combine ops. They produce one digest because the registry says the members involved are twins and
because host-added report material never enters. If this test fails, either a kernel changed or a
twin claim is wrong, and both are exactly what check 2 exists to say out loud.

Runs on CPU: both tables are built without touching a GPU (the callables are bound, never called).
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
from isoexec.runtimes.eager.host import trainer_op_table


@pytest.fixture(autouse=True)
def _no_sm90_norm(monkeypatch):
    """The oracle track's synthetic fixtures have a 32-wide GDN value head, which norms_sm90 has no
    kernel for and REFUSES; every other family the arch selects is exercised here as it ships."""
    from isoexec.ops import _dispatch

    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, _dispatch.ARCH, None)


def _engine_op_table():
    pytest.importorskip("vllm", reason="the engine table is built by the vLLM wrapper")
    from isoexec.runtimes.vllm.wrapper import (
        engine_op_table,
    )

    return engine_op_table


@pytest.mark.parametrize("model", ["tiny_moe", "tiny_dense"])
def test_the_two_hosts_digest_equal(model):
    engine_op_table = _engine_op_table()
    cfg = tiny_configs()[model]
    registry = build_registry()
    trainer = trainer_op_table(cfg)
    engine = engine_op_table(cfg, trainer)
    check_inputs(trainer, registry)
    check_inputs(engine, registry)
    # The engine table is built FROM the trainer table, so both sides shrink together: an empty
    # trainer table makes both views `{}` and both digests the hash of nothing, and this file's
    # "whole claim in one assertion" would be an assertion about zero ops.
    assert trainer.op_ids(), "the trainer table binds no ops; there is nothing to digest"
    view = execution_view(trainer, registry)
    assert view, "the trainer table folded to no ops; there is nothing to compare"
    assert view == execution_view(engine, registry)
    precision = precision_for(cfg, "bf16_triton")
    assert execution_digest(trainer, precision, registry) == execution_digest(engine, precision, registry)


def test_the_engine_fuses_stages_the_trainer_binds_standalone():
    """The asymmetry the twin classes see through, spelled out so a change to it is visible."""
    engine_op_table = _engine_op_table()
    cfg = tiny_configs()["tiny_moe"]
    trainer = trainer_op_table(cfg)
    engine = engine_op_table(cfg, trainer)
    assert "conv.short" in trainer and "conv.short" not in engine
    # The engine's fused core names, per owned op, the impl whose bits it computes for that op.
    assert dict(engine["gdn.core"].owns) == {
        "conv.short": trainer["conv.short"].impl_id,
        "gdn.l2norm": engine["gdn.core"].impl_id,
        "gdn.gating": engine["gdn.core"].impl_id,
    }
    expert_ids = ("cuda_wgmma_v1", "cuda_wgmma_v1")
    assert (trainer["moe.expert_mlp"].impl_id, engine["moe.expert_mlp"].impl_id) == expert_ids
    assert (trainer["logprobs.lm_head_slice"].impl_id, engine["logprobs.lm_head_slice"].impl_id) == (
        "identity",
        "sampled_rows",
    )
    registry = build_registry()
    view = execution_view(engine, registry)
    conv_impl = trainer["conv.short"].impl_id
    expected = f"conv.short:{conv_impl}" if conv_impl == "sm90_cuda_v1" else "gdn.cpr"
    assert view["conv.short"] == {"twin_class": expected, "inputs": {}}
    assert view["moe.expert_mlp"]["twin_class"] == "moe.expert_mlp.sm90_wgmma_v1"
