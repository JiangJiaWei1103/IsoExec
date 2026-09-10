"""L0 (CPU): the rope angle table is built ONCE per forward and carried on the ``SequenceContext``.

This is the test whose absence let ``938372b`` delete the hoist in silence. A redundant recompute of
a pure function is bit-neutral by construction, so no bitwise gate can see it -- the only thing that
can is a call counter. ``rotary_freqs`` is 8 kernel launches (``arange``, ``div``, ``pow`` x2,
``reciprocal``, ``mul``, ``_to_copy``, ``outer``) and on the engine it drags 7 more behind it through
``ops/rope/rope_fused.py::cos_sin_bshd``, so "once per row" instead of "once per forward" costs
+56 launches per 9B trainer forward and +105 per decode step.

Two call paths are covered because two exist: ``Stack.forward`` (the engines, the eager host) fills
the field before the layer loop, and a host that drives the layer loop itself (the Megatron and
FSDP2 stage modules) gets the same one table from its first ``Attention.forward``.
"""

from dataclasses import replace

import pytest
import torch

from isoexec.common import (
    build_unified_model,
    make_sequence_context,
)
from isoexec.common import rope as rope_mod
from isoexec.common.reference import reference_table
from isoexec.common.stack import positions_for_packed
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import Attn


def _two_attention_row_config():
    """``tiny_moe`` with a SECOND softmax row: one attention row can never show a per-row recompute
    (it computes once either way), which is exactly why the tiny checkpoint is blind to this."""
    cfg = tiny_configs()["tiny_moe"]
    spec = next(m for m, _ in cfg.layers if isinstance(m, Attn))
    rows = list(cfg.layers)
    swapped = next(i for i, (m, _) in enumerate(rows) if not isinstance(m, Attn))
    rows[swapped] = (spec, rows[swapped][1])
    cfg2 = replace(cfg, layers=tuple(rows))
    assert sum(isinstance(m, Attn) for m, _ in cfg2.layers) >= 2
    return cfg2


def _model_and_batch(cfg):
    m = build_unified_model(cfg, reference_table()).to_empty(device="cpu")
    torch.manual_seed(0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.copy_((torch.randn(p.shape) * 0.05).to(p.dtype))
            elif "A_log" in n:
                p.copy_(torch.log(torch.rand(p.shape) * 15 + 1).to(p.dtype))
            else:
                p.copy_((torch.randn(p.shape) * 0.1).to(p.dtype))
    lens = [9, 14]
    ids = torch.randint(2, 2048, (sum(lens),), generator=torch.Generator().manual_seed(7))
    cu = torch.tensor([0, 9, 23], dtype=torch.int32)
    return m, ids, cu, lens


class _Counter:
    """Counts every call to the angle function, whoever makes it."""

    def __init__(self):
        self.real, self.n = rope_mod.rotary_freqs, 0

    def __enter__(self):
        def counted(positions, theta, rotary_dim):
            self.n += 1
            return self.real(positions, theta, rotary_dim)

        rope_mod.rotary_freqs = counted
        return self

    def __exit__(self, *exc):
        rope_mod.rotary_freqs = self.real
        return False


def test_stack_forward_builds_the_angle_table_exactly_once():
    cfg = _two_attention_row_config()
    n_attn = sum(isinstance(m, Attn) for m, _ in cfg.layers)
    m, ids, cu, lens = _model_and_batch(cfg)
    seq = make_sequence_context(positions_for_packed(m.positions_fn, ids, cu), cu, max_q=max(lens))
    assert seq.rope_freqs is None and seq.rope_cos_sin is None, "a host builds a context with the fields empty"
    with _Counter() as c, torch.no_grad():
        out = m.forward(m.embed_input_ids(ids), seq, {})
    assert c.n == 1, f"{n_attn} attention rows made {c.n} angle tables; the hoist is gone"
    # ... and what they were handed is bit-for-bit the table each row would have built for itself:
    # the recompute was redundant, not merely cheap.
    spec = next(m_ for m_, _ in cfg.layers if isinstance(m_, Attn))
    want = rope_mod.rotary_freqs(seq.positions, float(spec.rope_theta), spec.rotary_dim)
    assert seq.rope_freqs is not None and seq.rope_freqs.dtype == torch.float32
    assert tuple(seq.rope_freqs.shape) == (int(ids.shape[0]), spec.rotary_dim // 2)
    assert torch.equal(seq.rope_freqs.view(torch.int32), want.view(torch.int32))
    assert torch.isfinite(out.hidden.float()).all()


def test_a_host_that_drives_the_layer_loop_itself_needs_no_change():
    """What ``runtimes/megatron/host.run_layers`` and ``runtimes/fsdp2/host._run_layers``
    do: iterate the blocks, never calling ``Stack.forward``. The first attention row fills the
    field, the rest read it -- one table, no host edit."""
    cfg = _two_attention_row_config()
    m, ids, cu, lens = _model_and_batch(cfg)
    seq = make_sequence_context(positions_for_packed(m.positions_fn, ids, cu), cu, max_q=max(lens))
    with _Counter() as c, torch.no_grad():
        h = m.embed_input_ids(ids)
        for layer in m.lm.layers:
            h = layer(h, seq, {})
    assert c.n == 1, f"host-driven layer loop made {c.n} angle tables"
    assert seq.rope_freqs is not None


def test_carrying_the_table_moves_no_bits():
    """The same forward with the table carried and with it rebuilt per row must agree bit for bit.
    The per-row arm is produced by clearing the field between rows -- the pre-hoist behaviour."""
    cfg = _two_attention_row_config()
    m, ids, cu, lens = _model_and_batch(cfg)

    def run(per_row: bool):
        seq = make_sequence_context(positions_for_packed(m.positions_fn, ids, cu), cu, max_q=max(lens))
        with torch.no_grad():
            h = m.embed_input_ids(ids)
            for layer in m.lm.layers:
                if per_row:
                    seq.rope_freqs = None
                h = layer(h, seq, {})
            return m.compute_logits(h)

    a, b = run(False), run(True)
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


def test_a_config_whose_rows_disagree_on_rope_refuses_at_build():
    """Carrying one table is only correct because every softmax row of a shipped model wants the
    same one. A config that broke that must REFUSE, not silently serve row 0's angles to row 5."""
    cfg = _two_attention_row_config()
    rows = list(cfg.layers)
    i, j = [k for k, (mx, _) in enumerate(rows) if isinstance(mx, Attn)][:2]
    rows[j] = (replace(rows[j][0], rope_theta=rows[i][0].rope_theta * 2.0), rows[j][1])
    try:
        build_unified_model(replace(cfg, layers=tuple(rows)), reference_table())
    except ValueError as e:
        assert "disagree" in str(e) and "rope_theta" in str(e), str(e)
    else:
        raise AssertionError("a mixed-rope config must refuse at build")


def test_the_fused_paths_cos_sin_also_ride_the_context_and_nothing_is_cached_elsewhere():
    """``ops/rope/rope_fused.py`` derives a second per-forward table (the bshd cos/sin the Triton
    kernel reads) from the angle table. It parks it on ``SequenceContext.rope_cos_sin`` -- not on the
    freqs tensor and not in a module-level slot, both of which this tree has had and both of which
    are hidden per-forward state. Runs on CPU: `cos_sin_bshd` is two torch expressions."""
    rf = pytest.importorskip("isoexec.ops.rope.rope_fused", reason="needs triton importable")
    freqs = torch.outer(torch.arange(6, dtype=torch.float32), torch.tensor([1.0, 0.5, 0.25, 0.125]))
    seq = make_sequence_context(torch.arange(6, dtype=torch.int64), torch.tensor([0, 6], dtype=torch.int32), max_q=6)
    seq.rope_freqs = freqs
    assert seq.rope_cos_sin is None

    rf.HOIST_STATS.update(calls=0, computes=0)
    got = [rf.cos_sin_bshd(freqs, torch.bfloat16, 8, seq=seq) for _ in range(9)]  # 9 rows, one forward
    assert rf.HOIST_STATS == {"calls": 9, "computes": 1}, rf.HOIST_STATS
    assert seq.rope_cos_sin is not None and all(p[0] is got[0][0] and p[1] is got[0][1] for p in got)

    # No context => nowhere to park => every call computes. If this ever hoists, a module-level cache
    # is back; the two named ones must also stay gone.
    rf.HOIST_STATS.update(calls=0, computes=0)
    for _ in range(9):
        rf.cos_sin_bshd(freqs, torch.bfloat16, 8)
    assert rf.HOIST_STATS["computes"] == 9, rf.HOIST_STATS
    assert not hasattr(rf, "_HOIST_ENTRY") and not hasattr(rf, "_BSHD_CACHE_ATTR")
    assert "_ix_rope_bshd_cos_sin" not in getattr(freqs, "__dict__", {})

    # A new forward is a new context, so it recomputes rather than inheriting.
    seq2 = make_sequence_context(torch.arange(6, dtype=torch.int64), torch.tensor([0, 6], dtype=torch.int32), max_q=6)
    rf.HOIST_STATS.update(calls=0, computes=0)
    rf.cos_sin_bshd(freqs, torch.bfloat16, 8, seq=seq2)
    assert rf.HOIST_STATS["computes"] == 1


def test_the_fields_default_empty_and_are_the_only_things_the_model_writes():
    cfg = tiny_configs()["tiny_moe"]
    m, ids, cu, lens = _model_and_batch(cfg)
    seq = make_sequence_context(positions_for_packed(m.positions_fn, ids, cu), cu, max_q=max(lens))
    before = (seq.positions, seq.cu_seqlens, seq.max_q, seq.max_kv, seq.input_ids)
    with torch.no_grad():
        m.forward(m.embed_input_ids(ids), seq, {})
    after = (seq.positions, seq.cu_seqlens, seq.max_q, seq.max_kv, seq.input_ids)
    assert all(a is b for a, b in zip(before, after)), "the model rewrote a field that is the host's"
    assert seq.rope_freqs is not None
    # the eager twin computes cos/sin inside the vendored mcore function, so a trainer forward fills
    # `rope_freqs` and nothing else: the second field costs the eager path zero launches
    assert seq.rope_cos_sin is None
