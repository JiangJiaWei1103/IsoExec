"""PROOF 2, the stack's two ends (L0, CPU): ``nn.Embedding`` / ``nn.LMHead`` against ``common.Stack``.

The incumbent holds these as private inline classes (``_Embed``, ``_Head``) with the ops bound on
the ``Stack`` itself, so what is compared here is the composition the stack performs -- the lookup,
the head's input seam, the GEMM and its fp32 output boundary, and the padding trim -- against the
same composition carried by two components. Bit patterns, not ``allclose``, for the reasons
``_moe_fixtures.bits`` states.

The row selection and the log-softmax are resolved by ``LMHead._place`` on a TRAINER -- they are a
function of the side and of ``Placement.tp.group`` and of nothing a host holds -- so the cases below
compare what the component resolved for itself against what the incumbent stack binds, rather than
installing the stages first. On an ENGINE they stay unbound, and a call before the adapter fills
them refuses by name.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from isoexec.nn._slots import UnfilledSlotError
from isoexec.ops.logprobs.reference import ref_lm_head_slice, ref_log_softmax
from isoexec.ops.table import OpTable
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.stack import Stack

from . import _moe_fixtures as F

TOKENS = 12


def _stack(*, tied: bool) -> Stack:
    return Stack(F.config(F.spec(), tied_head=tied), reference_table(), device="cpu")


def _pair(*, tied: bool, seed: int, weight_scale: float = 1.0):
    """The incumbent stack and the two components, carrying the SAME embedding/head bytes."""
    stack = _stack(tied=tied)
    embed = F.embedding(device="cpu")
    head = F.head(tied_to=embed.weight if tied else None, device="cpu")
    embed.apply_placement(F.placement(), site="lm.embed", op_table=OpTable(mode="reference"))
    head.apply_placement(F.placement(), site="lm.head", op_table=OpTable(mode="reference"))
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        w = (torch.randn(F.PADDED_VOCAB, F.HIDDEN, generator=gen, dtype=torch.float32) * weight_scale).to(
            torch.bfloat16
        )
        stack.lm.embed.weight.copy_(w)
        embed.weight.copy_(w)
        if not tied:
            h = (torch.randn(F.PADDED_VOCAB, F.HIDDEN, generator=gen, dtype=torch.float32) * weight_scale).to(
                torch.bfloat16
            )
            stack.lm.head.weight.copy_(h)
            head.weight.copy_(h)
    return stack, embed, head


def _hidden(seed: int, scale: float = 1.0, *, plant_nan: bool = False) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    h = (torch.randn(TOKENS, F.HIDDEN, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)
    if plant_nan:
        h[3, 7] = float("nan")
    return h


def _ids(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, F.VOCAB, (TOKENS,), generator=gen, dtype=torch.int64)


@pytest.mark.parametrize("tied", [False, True])
def test_the_embedding_lookup_is_bit_identical(tied):
    stack, embed, _ = _pair(tied=tied, seed=5)
    ids = _ids(9)
    with torch.no_grad():
        assert torch.equal(F.bits(stack.embed_input_ids(ids)), F.bits(embed(ids)))


@pytest.mark.parametrize("tied", [False, True])
def test_the_head_gemm_is_bit_identical(tied):
    stack, _, head = _pair(tied=tied, seed=5)
    h = _hidden(13)
    with torch.no_grad():
        assert torch.equal(F.bits(stack.head_output(h)), F.bits(head.head_output(h)))
        assert torch.equal(
            F.bits(stack.head_output(h, replicated_tokens=True)),
            F.bits(head.head_output(h, replicated_tokens=True)),
        )


@pytest.mark.parametrize("tied", [False, True])
def test_compute_logits_agrees_with_the_row_selection_the_trainer_resolved(tied):
    """A trainer's slice is the identity over every row, resolved like any other stateless stage --
    so the identity report shows the reference provider and not a ``test`` substitution."""
    stack, _, head = _pair(tied=tied, seed=5)
    slice_stage = head.slots.resolved()["lm_head_slice"]
    assert slice_stage.provider == "ops.reference" and slice_stage.fn is ref_lm_head_slice
    h = _hidden(13)
    with torch.no_grad():
        left, right = stack.compute_logits(h), head(h)
    assert left.dtype is right.dtype is torch.float32
    assert right.shape == (TOKENS, F.VOCAB)  # padding columns trimmed on both sides
    assert torch.equal(F.bits(left), F.bits(right))


def test_an_engine_head_whose_stages_nothing_filled_refuses_as_an_installation_mistake():
    """The two slots an ENGINE genuinely owes: the sampler's rows and the engine's own group."""
    head = F.head(device="cpu")
    head.apply_placement(F.placement(side="engine"), site="lm.head", op_table=OpTable(mode="reference"))
    with pytest.raises(UnfilledSlotError, match=r"lm\.head\.lm_head_slice: .*engine adapter"):
        head(_hidden(13))
    with pytest.raises(UnfilledSlotError, match=r"lm\.head\.log_softmax: .*vocab-parallel"):
        head.log_probs(torch.zeros(2, 4), None, 1.0)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_the_log_softmax_the_trainer_resolved_agrees_with_the_incumbent(temperature):
    stack, _, head = _pair(tied=False, seed=5)
    assert head.slots.resolved()["log_softmax"].fn is ref_log_softmax
    h = _hidden(13)
    targets = _ids(21) % F.VOCAB
    with torch.no_grad():
        left = stack.compute_logprobs(stack.compute_logits(h), targets, temperature)
        right = head.log_probs(head(h), targets, temperature)
    assert torch.equal(F.bits(left), F.bits(right))


def test_the_head_agrees_bit_for_bit_on_nan_and_signed_zero_lanes(capsys):
    """The head GEMM is bf16 in and out with an exact widening at the boundary, so a tiny weight
    drives whole columns to signed zero while the fp32 conversion keeps the sign."""
    stack, _, head = _pair(tied=False, seed=5, weight_scale=1e-20)
    h = _hidden(13, 1e-20, plant_nan=True)
    with torch.no_grad():
        left, right = stack.compute_logits(h), head(h)
    lo = F.bits(left)
    assert torch.equal(lo, F.bits(right))
    neg_zero = torch.tensor(-0.0, dtype=torch.float32).view(torch.int32)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.Stack and nn.LMHead"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0


def test_a_tied_head_and_the_incumbent_read_the_same_bytes():
    """The incumbent reads ``lm.embed.weight`` when ``cfg.tied_head``; the component holds the same
    ``nn.Parameter`` object. Changing the embedding must move the head's output on both sides."""
    stack, embed, head = _pair(tied=True, seed=5)
    assert head.weight is embed.weight
    h = _hidden(13)
    with torch.no_grad():
        before = head.head_output(h).clone()
        embed.weight.mul_(2)
        stack.lm.embed.weight.mul_(2)
        after = head.head_output(h)
    assert not torch.equal(F.bits(before), F.bits(after))
    with torch.no_grad():
        assert torch.equal(F.bits(stack.head_output(h)), F.bits(after))


def test_the_embedding_records_the_vocab_parallel_movement_at_tp_above_one():
    """The registered impl id is PRESERVED -- the arithmetic is identical at every degree -- and the
    movement is recorded as an input instead."""
    embed = F.embedding()
    embed.apply_placement(F.placement(tp=4), site="lm.embed", op_table=OpTable(mode="reference"))
    lookup = embed.slots.resolved()["lookup"]
    assert lookup.op == "embed.lookup" and lookup.impl == "ref.embedding"
    assert lookup.inputs["vocab_parallel"] == "select_masked_then_tree_all_reduce"
    assert embed.slots.lookup.__name__ == "vocab_parallel_embed_tp4"

    plain = F.embedding()
    plain.apply_placement(F.placement(tp=1), site="lm.embed", op_table=OpTable(mode="reference"))
    assert "vocab_parallel" not in plain.slots.resolved()["lookup"].inputs


def test_the_two_ends_hold_no_stray_modules():
    """Both are leaves: the walk refuses a parameter with no axis, and neither end has submodules."""
    for piece in (F.embedding(), F.head()):
        assert list(piece.named_children()) == []
        assert set(dict(piece.named_parameters())) == {"weight"}
    assert isinstance(F.embedding(), nn.Module)
