"""SM100 RoPE registry selection and model operand integration."""

from __future__ import annotations

import copy

import pytest
import torch

from isoexec.ops._testing import bitwise_equal

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="requires SM100"
)

DEV = "cuda"
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def _small_tables(monkeypatch):
    """The seam's table covers 262144 positions by default; the packs here reach ~200."""
    from isoexec.ops.attention.rope_sm100 import integration as I

    monkeypatch.setenv(I.MAX_POSITIONS_FLAG, "4096")


@pytest.fixture
def _reference_table_rows(monkeypatch):
    """Isolate operand plumbing from unrelated incumbent-table adapters."""
    from isoexec.ops import _dispatch

    for family in _dispatch.FAMILIES:
        monkeypatch.setitem(_dispatch.FAMILIES[family].archs, "sm100", None)


def test_the_sm100_rope_row_resolves_and_executes_its_declared_kernel():
    """The public table selects SM100 RoPE and preserves the direct kernel's bits."""
    from isoexec.ops import _dispatch
    from isoexec.ops.attention.rope_sm100 import build_table, rope
    from isoexec.ops.table import OpTable

    assert _dispatch.FAMILIES["rope"].archs["sm100"] == "attention.rope_sm100"
    assert _dispatch.selected("rope") == "attention.rope_sm100"
    binding = OpTable().bind("rope.apply", site="model.rope", facts={
        "style": "neox", "rotary_dim": 64, "theta": 1e6, "qk_norm": None,
    })
    assert binding.impl == "sm100_table_v1"
    q = torch.randn(17, 4, 64, device=DEV, dtype=BF).requires_grad_()
    k = torch.randn(17, 2, 64, device=DEV, dtype=BF).requires_grad_()
    positions = torch.arange(17, device=DEV)
    actual = binding.fn(q, k, style="neox", rotary_dim=64, seq=_seq([17], positions))
    expected = rope(q, k, positions, build_table(1e6, 64, 4096, DEV), style="neox")
    assert all(bitwise_equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_a_seam_that_does_not_select_the_family_keeps_the_existing_bindings(_reference_table_rows):
    """With the row absent the table falls back to the tree's reference bindings -- so every operand relation below is measured against a module that resolved eager."""
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.tests.incumbent.trainer_table import trainer_op_table

    table = trainer_op_table(tiny_configs()["tiny_dense"])
    assert table["rope.apply"].impl_id == "eager" and table["norms.qk"].impl_id == "eager_zero_centered"


def _seq(lengths, positions):
    from isoexec.schema import SequenceContext

    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32, device=DEV)
    return SequenceContext(positions=positions, cu_seqlens=cu, max_q=max(lengths))


def _stub(module, captured):
    module.mm = lambda x, w: (x.float() @ w.float().t()).to(x.dtype)
    module.row_parallel = lambda x, w: (x.float() @ w.float().t()).to(x.dtype)

    def core(*args, **kw):
        captured.append(args)
        if len(args) == 6:  # gqa: (q, k, v, cu, max_q, scale)
            return torch.zeros_like(args[0])
        q_nope = args[0]
        return torch.zeros(q_nope.shape[0], q_nope.shape[1], 16, dtype=q_nope.dtype, device=DEV)

    module.core = core


def _init(module, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_((torch.randn(p.shape, device=DEV, generator=g) * 0.3).to(p.dtype))


def _rebound_table(cfg, *, fused: bool):
    """`trainer_op_table(cfg)` with this package's seam substituted for the rope stage."""
    from isoexec.ops.attention.rope_sm100 import integration as I
    from isoexec.tests.incumbent.bindings import OpBinding, OpTable
    from isoexec.tests.incumbent.trainer_table import trainer_op_table

    base = trainer_op_table(cfg)
    entries = {k: base[k] for k in base.op_ids()}
    if fused:
        entries.pop("rope.apply", None)
        entries["norms.qk"] = OpBinding(I.qk_norm_rope(cfg), I.QK_IMPL,
                                        owns={"rope.apply": I.ROPE_IMPL},
                                        pins={"convention": cfg.norm})
    else:
        entries["rope.apply"] = OpBinding(I.rope_apply(cfg), I.ROPE_IMPL)
    return OpTable(entries)


def test_qwen_attention_uses_fused_qk_norm_rope(_reference_table_rows):
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.ops.attention.rope_sm100 import build_table, qk_norm_rope
    from isoexec.tests.incumbent.attention import Attention

    cfg = tiny_configs()["tiny_dense"]
    table = _rebound_table(cfg, fused=True)
    assert "rope.apply" not in table and table["norms.qk"].impl_id == "sm100_qk_norm_rope_v1"
    idx, spec = next((i, m) for i, (m, _) in enumerate(cfg.layers) if type(m).__name__ == "Attn")
    attn = Attention(cfg, spec, f"layers.{idx}", table, DEV)
    # One stage owns both ops, and it is the fused one -- the module never resolves rope.apply.
    assert attn.qk_rope.op_ids == ("norms.qk",) and "rope.apply" not in attn.describe()
    _init(attn, 1)
    captured = []
    _stub(attn, captured)
    lengths = [7, 1, 33]
    T = sum(lengths)
    x = (torch.randn(T, cfg.hidden, device=DEV) * 0.5).to(BF)
    pos = torch.cat([torch.arange(n, device=DEV) + 5 for n in lengths])
    with torch.no_grad():
        attn(x, _seq(lengths, pos))
    q, k = captured[-1][0], captured[-1][1]
    hq, hk, d = spec.num_q_heads, spec.num_kv_heads, spec.head_dim
    q_raw = attn.mm(x, attn.q).view(T, hq, d)
    k_raw = attn.mm(x, attn.k).view(T, hk, d)
    tab = build_table(spec.rope_theta, spec.rotary_dim, 4096, DEV, mrope_section=spec.mrope_section,
                      mrope_interleaved=spec.mrope_interleaved)
    with torch.no_grad():
        rq, rk = qk_norm_rope(q_raw, k_raw, attn.q_norm, attn.k_norm, pos, tab, cfg.rms_eps)
    assert bitwise_equal(q, rq) and bitwise_equal(k, rk)
    # the same token in a different pack -> the same q/k bits
    captured.clear()
    with torch.no_grad():
        attn(x[7:8], _seq([1], pos[7:8]))
    assert bitwise_equal(captured[-1][0], q[7:8]) and bitwise_equal(captured[-1][1], k[7:8])
    # Production refuses the unqualified atomic weight-gradient reduction.
    xg = x.detach().clone().requires_grad_()
    with pytest.raises(RuntimeError, match="forward-only"):
        attn(xg, _seq(lengths, pos))


def test_qwen_attention_stage_is_batch_invariant(_reference_table_rows):
    """The bound fused stage gives a token the same bits in a packed batch or alone."""
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.tests.incumbent.attention import Attention

    cfg = tiny_configs()["tiny_dense"]
    idx, spec = next((i, m) for i, (m, _) in enumerate(cfg.layers) if type(m).__name__ == "Attn")
    attn = Attention(cfg, spec, f"layers.{idx}", _rebound_table(cfg, fused=True), DEV)
    _init(attn, 1)
    captured = []
    _stub(attn, captured)
    lengths = [7, 1, 33]
    x = (torch.randn(sum(lengths), cfg.hidden, device=DEV) * 0.5).to(BF)
    pos = torch.cat([torch.arange(n, device=DEV) + 5 for n in lengths])
    with torch.no_grad():
        attn(x, _seq(lengths, pos))
        full = (captured[-1][0], captured[-1][1])
        for row in (0, 7, 17, 40):
            captured.clear()
            attn(x[row:row + 1], _seq([1], pos[row:row + 1]))
            assert bitwise_equal(captured[-1][0], full[0][row:row + 1])
            assert bitwise_equal(captured[-1][1], full[1][row:row + 1])


def test_mla_rope_reads_raw_interleaved_lanes(_reference_table_rows):
    from isoexec.models.glm4_7_flash import config_from_hf
    from isoexec.models.tests.test_glm4_7_flash_cpu import HF
    from isoexec.ops.attention.rope_sm100 import build_table, rope
    from isoexec.tests.incumbent.mla import LatentAttention

    cfg = config_from_hf(copy.deepcopy(HF))
    table = _rebound_table(cfg, fused=False)
    assert table["rope.apply"].impl_id == "sm100_table_v1"
    idx, spec = next((i, m) for i, (m, _) in enumerate(cfg.layers) if type(m).__name__ == "MLA")
    mla = LatentAttention(cfg, spec, f"layers.{idx}", table, DEV)
    _init(mla, 2)
    captured = []
    _stub(mla, captured)
    mla.norm = lambda x, w, eps: x
    T = 40
    x = (torch.randn(T, cfg.hidden, device=DEV) * 0.5).to(BF)
    pos = torch.arange(T, device=DEV) * 3
    with torch.no_grad():
        mla(x, _seq([T], pos))
    _, q_pe, _, k_pe = captured[-1][:4]
    s = spec
    ql = mla.mm(x, mla.q_down)
    qf = mla.mm(ql, mla.q_up).view(T, s.num_q_heads, s.head_dim)
    kv = mla.mm(x, mla.kv_down)
    tab = build_table(s.rope_theta, s.rotary_dim, 4096, DEV)
    rq, rk = rope(qf[..., s.qk_nope_head_dim:], kv[:, s.kv_lora_rank:].unsqueeze(1), pos, tab,
                  style="interleaved", out_style="neox")
    assert bitwise_equal(q_pe, rq) and bitwise_equal(k_pe, rk.squeeze(1))
    # rotate-half order, as the gather path produces: undoing the gather gives interleaved rope values
    def gather(t):
        return t.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)

    ref = rope(gather(qf[..., s.qk_nope_head_dim:]), None, pos, tab)[0]
    assert bitwise_equal(q_pe, ref)


def test_mla_rope_is_batch_invariant(_reference_table_rows):
    """The MLA stage's raw interleaved RoPE bits do not depend on neighboring rows."""
    from isoexec.models.glm4_7_flash import config_from_hf
    from isoexec.models.tests.test_glm4_7_flash_cpu import HF
    from isoexec.tests.incumbent.mla import LatentAttention

    cfg = config_from_hf(copy.deepcopy(HF))
    idx, spec = next((i, m) for i, (m, _) in enumerate(cfg.layers) if type(m).__name__ == "MLA")
    mla = LatentAttention(cfg, spec, f"layers.{idx}", _rebound_table(cfg, fused=False), DEV)
    _init(mla, 2)
    captured = []
    _stub(mla, captured)
    mla.norm = lambda x, w, eps: x
    x = (torch.randn(40, cfg.hidden, device=DEV) * 0.5).to(BF)
    pos = torch.arange(40, device=DEV) * 3
    with torch.no_grad():
        mla(x, _seq([40], pos))
        full = (captured[-1][1], captured[-1][3])
        for row in (0, 7, 23, 39):
            captured.clear()
            mla(x[row:row + 1], _seq([1], pos[row:row + 1]))
            assert bitwise_equal(captured[-1][1], full[0][row:row + 1])
            assert bitwise_equal(captured[-1][3], full[1][row:row + 1])
