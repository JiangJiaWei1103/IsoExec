"""``shard()``'s context-parallel seam: what the table binds at cp=2, and which MODELS refuse."""

from __future__ import annotations

import pytest

from isoexec.core.bindings import CP_GATHER
from isoexec.runtimes import parallel as P
from isoexec.schema import GDN, Attn, Axis, Mlp, ModelConfig, Placement
from isoexec.tests.incumbent import shard as incumbent_shard
from isoexec.tests.incumbent import table as incumbent_table

ATTN = Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0)


#: 256 and not 32. The two cases below that build an incumbent ``OpTable`` bind the ARCH's norm
#: recipe, and on the fleet's sm90 node ``norms_sm90`` has a forward for a closed set of normalized
#: widths (``ops/norms/norms_sm90/ops.py::supported_width``: a multiple of 256, or 128 or 384). A
#: 32-wide synthetic model has no sm90 norm at all, so the table refused to assemble before this
#: file could ask it anything about context parallelism. The width is not what either case is about.
def _cfg(*rows) -> ModelConfig:
    return ModelConfig(model_id="tiny", hidden=256, vocab=128, padded_vocab=128, layers=tuple(rows))


def _placement(cp: int = 2) -> Placement:
    one = Axis(1, 0, None)
    return Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=Axis(cp, 0, object() if cp > 1 else None), side="trainer", leaves=8)


def test_a_dense_attention_model_is_admitted_and_everything_else_names_its_row():
    incumbent_shard._refuse_context_parallel_rows(_cfg((ATTN, Mlp(intermediate_size=16))), _placement())
    gdn = GDN(num_key_heads=2, num_value_heads=2, key_head_dim=8, value_head_dim=8, conv_kernel=4)
    with pytest.raises(P.ShardError, match="row 1 is GDN"):
        incumbent_shard._refuse_context_parallel_rows(_cfg((ATTN, Mlp(intermediate_size=16)), (gdn, Mlp(intermediate_size=16))), _placement())
    with pytest.raises(P.ShardError, match="row 0 is MoE"):
        incumbent_shard._refuse_context_parallel_rows(_cfg((ATTN, Mlp(intermediate_size=16, num_experts=4, top_k=2))), _placement())
    # cp == 1 judges nothing: every model keeps working exactly as before.
    incumbent_shard._refuse_context_parallel_rows(_cfg((gdn, Mlp(intermediate_size=16, num_experts=4, top_k=2))), _placement(cp=1))


def test_the_table_keeps_the_attention_binding_and_gains_the_registered_gather():
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    cfg = _cfg((ATTN, Mlp(intermediate_size=16)))
    table = trainer_op_table(cfg)
    placement = _placement()
    facts = incumbent_shard.validate_placement(placement, table)
    sharded = incumbent_table.sharded_op_table(table, placement, facts)
    before, after = table["attention.core.gqa"], sharded["attention.core.gqa"]
    assert (after.impl_id, dict(after.pins)) == (before.impl_id, dict(before.pins)), "the digest must not move"
    assert after.fn is not before.fn and after.fn.cp_layout == "gather_full_keep_owned"
    gather = sharded[CP_GATHER]
    assert gather.impl_id == "all_gather_unzigzag_fwd_sum_rs_bwd"
    # Only the degree is the caller's; the layout and its two-contributor backward ARE the impl.
    assert dict(gather.pins) == {"cp": 2}
    assert CP_GATHER not in table and incumbent_table.sharded_op_table(table, _placement(cp=1), facts) is table


def test_the_gather_is_registered_and_placement_scoped():
    from isoexec.tests.incumbent.checks import PLACEMENT_SCOPED, execution_digest, execution_view
    from isoexec.core.registry_build import build_registry
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    assert CP_GATHER in PLACEMENT_SCOPED
    cfg = _cfg((ATTN, Mlp(intermediate_size=16)))
    table = trainer_op_table(cfg)
    placement = _placement()
    sharded = incumbent_table.sharded_op_table(table, placement, incumbent_shard.validate_placement(placement, table))
    registry = build_registry()
    assert "all_gather_unzigzag_fwd_sum_rs_bwd" in set(registry.get_op("collectives.cp_gather").impls)
    # Compare numerical execution settings after resolving placement-specific bindings.
    assert CP_GATHER not in execution_view(sharded, registry)
    assert execution_view(sharded, registry) == execution_view(table, registry)
    assert execution_digest(sharded, {}, registry) == execution_digest(table, {}, registry)
