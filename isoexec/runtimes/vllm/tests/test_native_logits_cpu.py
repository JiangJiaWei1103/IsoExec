"""Inference gathers BF16 head shards while preserving public FP32 logits."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.core.bindings import BoundOp
from isoexec.nn import LMHead
from isoexec.runtimes.vllm import model as native


@pytest.mark.parametrize("world,rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("vocab", [7, 8])
def test_logits_gather_before_widening_preserves_bits_slice_and_padding(monkeypatch, world, rank, vocab):
    group = torch.distributed.ProcessGroup(rank, world)
    head = LMHead(vocab=vocab, padded_vocab=8, hidden=4, device="cpu")
    head.tp_group = group
    weights = (torch.arange(32).reshape(8, 4).float() / 37).to(torch.bfloat16)
    head.weight = torch.nn.Parameter(weights.chunk(world)[rank].clone())
    hidden = (torch.arange(12).reshape(3, 4).float() / 13).to(torch.bfloat16)
    calls = []

    def select(value):
        calls.append("slice")
        return value[1:]

    def bind(op, fn):
        return BoundOp(op, "cpu_fixture", None, "test", fn=fn)

    head.slots.lm_head_slice = bind("logprobs.lm_head_slice", select)
    head.slots.tp_copy = bind("collectives.tp_copy", lambda value: value)
    head.slots.head = bind("logprobs.head", lambda value, weight: value @ weight.t())
    shards = [hidden[1:] @ weight.t() for weight in weights.chunk(world)]

    def gather(local, actual_group):
        assert actual_group is group
        assert local.dtype == torch.bfloat16
        assert torch.equal(local, shards[rank])
        calls.append("gather")
        return torch.cat(shards, dim=-1)

    monkeypatch.setattr(native, "gather_vocab", gather)
    actual = native.VllmModel.compute_logits(SimpleNamespace(head=head, _tp_group=group), hidden)
    # The previous native path widened each shard before gathering. Widening
    # after this byte-copy collective must preserve every public output bit.
    previous = torch.cat([shard.float() for shard in shards], dim=-1)[:, :vocab]
    assert actual.dtype == torch.float32 and actual.shape == (2, vocab)
    assert torch.equal(actual, previous)
    assert calls == (["slice"] if world == 1 else ["slice", "gather"])


def test_nonfinal_pipeline_stage_has_no_logits():
    assert native.VllmModel.compute_logits(SimpleNamespace(head=None), torch.empty(1, 4)) is None
