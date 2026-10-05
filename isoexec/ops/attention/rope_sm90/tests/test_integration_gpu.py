"""rope_sm90 wiring: the model modules call the bound kernels with the right operands.

Module-level (no attention core, no GEMM provider): ``isoexec/tests/incumbent/attention.Attention`` and
``isoexec/tests/incumbent/mla.LatentAttention`` are built from the host tables the arch selected, their projection and
core callables are replaced by plain stubs, and the q/k handed to the core are captured.
"""

from __future__ import annotations

import copy

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.schema import Attn, MLA

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires SM90"
)

DEV = "cuda"
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def _rope_selected(monkeypatch):
    """The subject here is rope_sm90; norms is put back on the reference impls because the tiny
    fixture's 32-wide gated norm has no sm90 kernel and it has its own battery."""
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, "sm90", None)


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


def test_qwen_attention_uses_fused_qk_norm_rope():
    from isoexec.tests.incumbent.attention import Attention
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.ops.attention.rope_sm90 import qk_norm_rope
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    cfg = tiny_configs()["tiny_dense"]
    table = trainer_op_table(cfg)
    assert "rope.apply" not in table and table["norms.qk"].impl_id == "sm90_qk_norm_rope_v2"
    idx, spec = next((i, m) for i, (m, _) in enumerate(cfg.layers) if type(m).__name__ == "Attn")
    assert isinstance(spec, Attn)
    attn = Attention(cfg, spec, f"layers.{idx}", table, DEV)
    assert getattr(attn.qk_rope, "op_ids") == ("norms.qk",) and "rope.apply" not in attn.describe()
    assert isinstance(attn.q_norm, torch.Tensor) and isinstance(attn.k_norm, torch.Tensor)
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
    from isoexec.ops.attention.rope_sm90 import build_table

    tab = build_table(spec.rope_theta, spec.rotary_dim, 4096, DEV, mrope_section=spec.mrope_section,
                      mrope_interleaved=spec.mrope_interleaved)
    rq, rk = qk_norm_rope(q_raw, k_raw, attn.q_norm, attn.k_norm, pos, tab, cfg.rms_eps)
    assert bitwise_equal(q, rq) and bitwise_equal(k, rk)
    # the same token in a different pack -> the same q/k bits
    captured.clear()
    with torch.no_grad():
        attn(x[7:8], _seq([1], pos[7:8]))
    assert bitwise_equal(captured[-1][0], q[7:8]) and bitwise_equal(captured[-1][1], k[7:8])
    # trainer backward reaches the norm weights through the fused kernel
    captured.clear()
    xg = x.detach().clone().requires_grad_()
    out = attn(xg, _seq(lengths, pos))
    qg = captured[-1][0]
    (gq, gw) = torch.autograd.grad(qg.float().square().sum(), (xg, attn.q_norm))
    assert gq.abs().sum() > 0 and gw.abs().sum() > 0


def test_a_seam_that_does_not_select_the_family_keeps_the_existing_bindings(monkeypatch):
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.ops import _dispatch
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    monkeypatch.setitem(_dispatch.FAMILIES["rope"].archs, "sm90", None)

    table = trainer_op_table(tiny_configs()["tiny_dense"])
    assert table["rope.apply"].impl_id == "eager" and table["norms.qk"].impl_id == "eager_zero_centered"


def test_mla_rope_reads_raw_interleaved_lanes():
    from isoexec.tests.incumbent.mla import LatentAttention
    from isoexec.models.glm4_7_flash import config_from_hf
    from isoexec.models.tests.test_glm4_7_flash_cpu import HF
    from isoexec.ops.attention.rope_sm90 import build_table, rope
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    cfg = config_from_hf(copy.deepcopy(HF))
    table = trainer_op_table(cfg)
    assert table["rope.apply"].impl_id == "sm90_table_v1"
    idx, spec = next((i, m) for i, (m, _) in enumerate(cfg.layers) if type(m).__name__ == "MLA")
    assert isinstance(spec, MLA)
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
    rq, rk = rope(qf[..., s.qk_nope_head_dim:], kv[:, s.kv_lora_rank:].unsqueeze(1), pos, tab, style="interleaved",
                  out_style="neox")
    assert rk is not None
    assert bitwise_equal(q_pe, rq) and bitwise_equal(k_pe, rk.squeeze(1))
    # rotate-half order, as the gather path produces: undoing the gather gives interleaved rope values
    gather = lambda t: t.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)  # noqa: E731
    ref = rope(gather(qf[..., s.qk_nope_head_dim:]), None, pos, tab)[0]
    assert (q_pe.float() - ref.float()).abs().max() < 1e-2
