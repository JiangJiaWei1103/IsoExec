"""The pipeline-stage name rule shared by the trainer stage, the engine stage and the weight receiver."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch.nn as nn

from isoexec.runtimes.parallel import (
    PlanFacts,
    ShardError,
    StageRows,
    decoder_row_namespaces,
    other_stage_prefixes,
    stage_names,
    stage_rows_of,
)
from isoexec.schema import Attn, Mlp, ModelConfig
from isoexec.tests.incumbent.shard import slice_stage


def _cfg(n: int = 4) -> ModelConfig:
    row = (Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0), Mlp(intermediate_size=16))
    return ModelConfig(model_id="tiny", hidden=32, vocab=128, padded_vocab=128, layers=(row,) * n)


STAGES = (StageRows(range(0, 2), True, False), StageRows(range(2, 4), False, True))


def _prefixes(cfg: ModelConfig, stage: StageRows) -> tuple[str, ...]:
    """The rule as a weight receiver reaches it: through the sharded model, not through a config."""
    return other_stage_prefixes(decoder_row_namespaces(SimpleNamespace(cfg=cfg)), stage)


def test_every_logical_name_is_held_by_exactly_one_stage_and_foreign_to_the_other():
    cfg = _cfg()
    held = [stage_names(cfg, stage) for stage in STAGES]
    assert held[0] and held[1] and not (held[0] & held[1])
    for mine, stage, theirs in ((held[0], STAGES[0], held[1]), (held[1], STAGES[1], held[0])):
        prefixes = _prefixes(cfg, stage)
        assert all(not name.startswith(prefixes) for name in mine), "a stage's own tensor looked foreign"
        assert all(name.startswith(prefixes) for name in theirs), "another stage's tensor looked local"


def test_the_prefix_rule_covers_synced_buffers_and_never_a_name_no_stage_has():
    cfg = _cfg()
    first = _prefixes(cfg, STAGES[0])
    assert "lm.layers.3.mlp.router.expert_bias".startswith(first)  # a buffer, not in the logical table
    assert "lm.final_norm.weight".startswith(first) and "lm.head.weight".startswith(first) and "mtp.0.x".startswith(first)
    assert not "lm.layers.1.mlp.router.expert_bias".startswith(first)
    assert not "lm.embed.weight".startswith(first)
    assert not "bogus.weight".startswith(first) and not "lm.layers.10.x".startswith(first)
    last = _prefixes(cfg, STAGES[1])
    assert "lm.embed.weight".startswith(last) and "lm.layers.0.mixer.q".startswith(last)
    assert not "lm.head.weight".startswith(last) and not "lm.layers.2.mixer.q".startswith(last)


def test_decoder_row_namespaces_answers_the_same_through_either_tier_door():
    cfg = _cfg()
    through_config = decoder_row_namespaces(SimpleNamespace(cfg=cfg))
    assert through_config == ("lm.layers.0", "lm.layers.1", "lm.layers.2", "lm.layers.3")
    # The component door: a family config under `cfg` answers nothing, and the `plan_facts` record
    # `shard_component` took of the whole tree does. Row kinds arrive unordered; row order is what
    # `other_stage_prefixes` indexes, so it is restored here and asserted.
    facts = PlanFacts(
        table={},
        row_kinds={"mtp.0.layers": "attn", "lm.layers.2": "gdn", "lm.layers.0": "attn",
                   "lm.layers.3": "attn", "lm.layers.1": "gdn"},
        expert_counts={},
    )
    family = SimpleNamespace(cfg=SimpleNamespace(hidden_size=32), plan_facts=facts)
    assert decoder_row_namespaces(family) == through_config
    with pytest.raises(ShardError, match="shard_component"):
        decoder_row_namespaces(SimpleNamespace(cfg=SimpleNamespace(hidden_size=32)))


def test_stage_rows_of_reads_the_shard_report():
    model = nn.Module()
    assert stage_rows_of(model) is None
    model.shard_report = {"placement": {}}
    assert stage_rows_of(model) is None
    model.shard_report = {"stage_rows": {"rows": [2, 4], "pre": False, "post": True}}
    assert stage_rows_of(model) == StageRows(range(2, 4), False, True)


class _Layer(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.index = index
        self.w = nn.Parameter(nn.init.zeros_(nn.Parameter(__import__("torch").empty(1))))


def _stack(n: int = 4) -> nn.Module:
    model = nn.Module()
    model.lm = nn.Module()
    model.lm.layers = nn.ModuleList(_Layer(i) for i in range(n))
    model.lm.embed, model.lm.final_norm, model.lm.head = nn.Linear(1, 1), nn.Linear(1, 1), nn.Linear(1, 1)
    model.mtp = nn.ModuleList([nn.Linear(1, 1)])
    return model


def test_slice_stage_keeps_global_row_names_and_the_right_ends():
    last = _stack()
    slice_stage(last, StageRows(range(2, 4), False, True))
    assert [layer.index for layer in last.lm.layers] == [2, 3]
    names = {n for n, _ in last.named_parameters()}
    assert "lm.layers.2.w" in names and "lm.layers.3.w" in names and "lm.layers.0.w" not in names
    assert last.lm.embed is None and last.lm.head is not None and last.lm.final_norm is not None and len(last.mtp) == 1
    first = _stack()
    slice_stage(first, StageRows(range(0, 2), True, False))
    assert first.lm.embed is not None and first.lm.head is None and first.lm.final_norm is None and len(first.mtp) == 0


@pytest.mark.parametrize("rows", [range(3, 5), range(-1, 2), range(0, 4, 2)])
def test_slice_stage_refuses_rows_outside_the_table(rows):
    with pytest.raises(ShardError, match="exceed the table"):
        slice_stage(_stack(), StageRows(rows, True, True))


def test_a_stage_reaches_only_the_ops_whose_sites_it_holds():
    from isoexec.runtimes.parallel import stage_reached_ops
    from isoexec.schema.kinds import region_ids_used

    cfg = _cfg()
    first, last = (stage_reached_ops(cfg, stage) for stage in STAGES)
    assert "embed.lookup" in first and "embed.lookup" not in last
    for op in ("logprobs.head", "logprobs.log_softmax", "norms.rms.final"):
        assert op in last and op not in first
    assert "mm" in first and "mm" in last  # every stage holds decoder rows
    assert first | last == region_ids_used(cfg)
    whole = stage_reached_ops(cfg, StageRows(range(0, 4), True, True))
    assert whole == region_ids_used(cfg)
