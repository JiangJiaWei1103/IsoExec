"""The q/k-norm + rope stage: one callable, resolved from what the table binds, same bits either way.

The mixer used to re-derive "is this the fused kernel" from ``norms.qk``'s owned ids and branch in
``forward``. These gates hold the replacement to the two things that made the branch correct: the
composed path runs the table's own norm and rope in the old order, and a fused binding is called
once with the signature the sm90 kernel declares.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from isoexec.tests.incumbent.bindings import OpBinding, OpTable, UnboundOpError
from isoexec.schema import make_sequence_context
from isoexec.ops.attention.reference import ref_rope_apply
from isoexec.ops.norms.reference import ref_qk_norm_zero_centered
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.rope import qk_rope_stage, resolve_rope
from isoexec.schema import Attn

SPEC = Attn(num_q_heads=4, num_kv_heads=2, head_dim=8, rope_theta=10000.0)
EPS = 1e-6


def _seq(T=6):
    return make_sequence_context(torch.arange(T), torch.tensor([0, 4, T], dtype=torch.int32), max_q=4)


def _operands(spec=SPEC, T=6):
    g = torch.Generator().manual_seed(11)

    def r(*shape):
        return (torch.randn(*shape, generator=g) * 0.4).to(torch.bfloat16)

    return r(T, spec.num_q_heads, spec.head_dim), r(T, spec.num_kv_heads, spec.head_dim), r(spec.head_dim), r(spec.head_dim)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit patterns, so a signed zero and a NaN payload count as the differences they are."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _table(**overrides) -> OpTable:
    base = reference_table()
    entries = {op: base[op] for op in base.op_ids()}
    entries.update({k: v for k, v in overrides.items() if v is not None})
    for k, v in overrides.items():
        if v is None:
            entries.pop(k, None)
    return OpTable(entries)


def test_composed_path_is_the_old_norm_norm_rope_sequence_bit_for_bit():
    q, k, wq, wk = _operands()
    stage = qk_rope_stage(_table(), SPEC, resolve_rope(SPEC), "layers.0.mixer")
    assert stage.op_ids == ("rope.apply", "norms.qk")
    got_q, got_k = stage(q, k, wq, wk, EPS, _seq())

    rotary, seq = resolve_rope(SPEC), _seq()
    want_q, want_k = ref_rope_apply(
        ref_qk_norm_zero_centered(q, wq, EPS),
        ref_qk_norm_zero_centered(k, wk, EPS),
        rotary(seq.positions),
        style=rotary.style,
        rotary_dim=rotary.rotary_dim,
        seq=seq,
    )
    assert _same_bits(got_q, want_q) and _same_bits(got_k, want_k)


def test_a_row_without_qk_norm_resolves_no_norm_and_ropes_the_projections():
    spec = dataclasses.replace(SPEC, qk_norm=None)
    q, k, _, _ = _operands(spec)
    stage = qk_rope_stage(_table(), spec, resolve_rope(spec), "layers.0.mixer")
    assert stage.op_ids == ("rope.apply",)
    got_q, got_k = stage(q, k, None, None, EPS, _seq())

    rotary, seq = resolve_rope(spec), _seq()
    want_q, want_k = ref_rope_apply(q, k, rotary(seq.positions), style=rotary.style,
                                    rotary_dim=rotary.rotary_dim, seq=seq)
    assert _same_bits(got_q, want_q) and _same_bits(got_k, want_k)


@pytest.mark.parametrize("positions_only", [False, True])
def test_a_positions_only_binding_is_never_handed_the_per_forward_angles(positions_only):
    """``ops/attention/rope_sm90``'s table recipe reads ``seq.positions``; building the angle table for it
    would be eight launches a forward that nothing consumes.

    The INCUMBENT half. ``nn/tests/test_rope_hoist_cpu.py`` carries the twin over the tier
    production runs; this case alone stayed green while that branch was deleted from ``nn``.
    """
    seen = []

    def rope(q, k, freqs, *, style, rotary_dim, seq=None):
        seen.append(freqs)
        return q, k

    if positions_only:
        rope.positions_only = True
    stage = qk_rope_stage(_table(**{"rope.apply": OpBinding(rope, "probe")}), SPEC,
                          resolve_rope(SPEC), "layers.0.mixer")
    q, k, wq, wk = _operands()
    seq = _seq()
    stage(q, k, wq, wk, EPS, seq)
    assert (seen[0] is None) is positions_only
    assert (seq.rope_freqs is None) is positions_only


def test_a_binding_that_owns_rope_apply_serves_the_whole_stage_in_one_call():
    calls = []

    def fused(q, k, wq, wk, eps, *, seq, rotary, spec):
        calls.append((eps, rotary, spec))
        return q, k

    spec, rotary = SPEC, resolve_rope(SPEC)
    table = _table(**{"rope.apply": None,
                      "norms.qk": OpBinding(fused, "probe_fused", owns={"rope.apply": "probe_fused"},
                                            pins={"convention": "rms_zero_centered"})})
    stage = qk_rope_stage(table, spec, rotary, "layers.0.mixer")
    assert stage.op_ids == ("norms.qk",)
    q, k, wq, wk = _operands()
    stage(q, k, wq, wk, EPS, _seq())
    assert calls == [(EPS, rotary, spec)], "the row's construction-time facts reach the kernel unchanged"


def test_an_unowned_rotation_refuses_at_bind_rather_than_at_the_first_forward():
    spec = dataclasses.replace(SPEC, qk_norm=None)
    with pytest.raises(UnboundOpError, match="rope.apply"):
        qk_rope_stage(_table(**{"rope.apply": None}), spec, resolve_rope(spec), "layers.0.mixer")
