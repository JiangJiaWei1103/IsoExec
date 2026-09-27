"""L0 (CPU): the GDN mixer's six input projections run as ONE ``mm`` over the packed weight view.

``GDN.forward`` always takes the fused path (a table binds ``mm`` once, so all six sites resolve to
the same callable -- the only case the column-independence argument applies to); the six outputs are
column views of that one GEMM's output, and when ``gdn.core`` owns the conv nothing copies them
before the core sees them. Bit-equality of the fused GEMM against six separate ones is the ``mm``
region's own contract (fixed K-order, no split-K; cuBLASLt shapes admitted only bit-equal to that
kernel) and is proven on the GPU by gate_eager_oracle / gate_vllm_engine; here the reference table's fp32
matmul is checked the same way, which on CPU holds because the reference upcasts and rounds once per
element.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.tests.incumbent.gdn import GDN
from isoexec.ops.mm.reference import ref_mm
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import GDN as GdnSpec
from isoexec.schema import SequenceContext

ROLES = ("q", "k", "v", "z", "beta", "alpha")


class _AtenLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func.overloadpacket))
        return func(*args, **(kwargs or {}))


class _Spy:
    """Stands in for ``mm`` and ``gdn.core``: records what the module hands the core, and where the
    aten log stood when the in_proj GEMM returned and when the core was called."""

    def __init__(self, log: _AtenLog) -> None:
        self.log = log
        self.args = None
        self.after_in_proj = None
        self.at_core = None

    def mm(self, x, w):
        out = ref_mm(x, w)
        if self.after_in_proj is None:
            self.after_in_proj = len(self.log.ops)
        return out

    def core(self, q, k, v, alpha, beta, a_log, dt_bias, cu_seqlens, chunk_size):
        self.args = (q, k, v, alpha, beta)
        self.at_core = len(self.log.ops)
        return torch.zeros(v.shape, dtype=v.dtype)

    @property
    def in_proj_to_core(self) -> list[str]:
        """The aten ops between the in_proj GEMM returning and the core being called."""
        return self.log.ops[self.after_in_proj : self.at_core]

    @property
    def up_to_core(self) -> list[str]:
        return self.log.ops[: self.at_core]


def _table(*, spy: "_Spy", conv_subsumed: bool) -> OpTable:
    base = reference_table()
    core = base["gdn.core"]
    owns = {**core.owns, **({"conv.short": "ref.conv_silu"} if conv_subsumed else {})}
    entries = {k: base[k] for k in base.op_ids() if not (conv_subsumed and k == "conv.short")}
    entries["gdn.core"] = OpBinding(spy.core, core.impl_id, owns=owns, pins=core.pins)
    entries["mm"] = OpBinding(spy.mm, base["mm"].impl_id)
    return OpTable(entries)


def _mixer(table: OpTable):
    cfg = tiny_configs()["tiny_moe"]
    row = next(((i, m) for i, (m, _) in enumerate(cfg.layers) if isinstance(m, GdnSpec)), None)
    assert row is not None, "tiny_moe has no GDN layer"
    m = GDN(cfg, row[1], f"lm.layers.{row[0]}", table, torch.device("cpu"))
    torch.manual_seed(0)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_((torch.randn(p.shape) * 0.05).to(p.dtype))
            p.requires_grad_(False)
    return cfg, m


def _seq(T: int) -> SequenceContext:
    return SequenceContext(
        positions=torch.arange(T, dtype=torch.int64),
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32),
        max_q=T,
    )


@pytest.mark.parametrize("conv_subsumed", [True, False])
def test_in_proj_is_one_mm_over_the_packed_weight_view(conv_subsumed):
    log = _AtenLog()
    spy = _Spy(log)
    cfg, m = _mixer(_table(spy=spy, conv_subsumed=conv_subsumed))
    T = 7
    x = (torch.randn(T, cfg.hidden) * 0.7).to(torch.bfloat16)
    seq = _seq(T)
    with log:
        m(x, seq)
    gemms = [o for o in spy.up_to_core if o in ("aten.mm", "aten.matmul", "aten.addmm")]
    assert len(gemms) == 1, spy.up_to_core  # one GEMM for all six projections, not six
    # every column is the same function of x and its weight rows as a separate GEMM computes
    off = 0
    out = ref_mm(x, torch.cat([getattr(m, r) for r in ROLES], dim=0))
    for r in ROLES:
        w = getattr(m, r)
        sep = ref_mm(x, w)
        assert torch.equal(out[:, off : off + w.shape[0]].contiguous().view(torch.int16), sep.view(torch.int16)), r
        off += w.shape[0]


def test_subsumed_conv_hands_the_core_adjacent_views_of_one_buffer():
    log = _AtenLog()
    spy = _Spy(log)
    cfg, m = _mixer(_table(spy=spy, conv_subsumed=True))
    T = 6
    x = (torch.randn(T, cfg.hidden)).to(torch.bfloat16)
    seq = _seq(T)
    with log:
        m(x, seq)
    moved = [o for o in spy.in_proj_to_core if o in ("aten.cat", "aten.copy_", "aten.clone", "aten.contiguous")]
    assert moved == [], spy.in_proj_to_core  # pure views between the GEMM and the core
    q, k, v, alpha, beta = spy.args
    base = q.untyped_storage().data_ptr()
    assert all(t.untyped_storage().data_ptr() == base for t in (k, v, alpha, beta))
    widths = {r: getattr(m, r).shape[0] for r in ROLES}
    off = 0
    offsets = {}
    for r in ROLES:
        offsets[r] = off
        off += widths[r]
    assert q.shape == (T, m.hk, m.dk) and q.storage_offset() == offsets["q"]
    assert k.shape == (T, m.hk, m.dk) and k.storage_offset() == offsets["k"]
    assert v.shape == (T, m.hv, m.dv) and v.storage_offset() == offsets["v"]
    assert beta.shape == (T, m.hv) and beta.storage_offset() == offsets["beta"]
    assert alpha.shape == (T, m.hv) and alpha.storage_offset() == offsets["alpha"]
    assert q.stride(0) == k.stride(0) == v.stride(0) == off  # one row of the packed GEMM output


def test_a_bound_conv_short_is_cat_then_split_and_a_table_with_neither_refuses():
    log = _AtenLog()
    spy = _Spy(log)
    cfg, m = _mixer(_table(spy=spy, conv_subsumed=False))
    T = 5
    x = (torch.randn(T, cfg.hidden)).to(torch.bfloat16)
    seq = _seq(T)
    with log:
        m(x, seq)
    assert "aten.cat" in spy.in_proj_to_core  # the trainer path builds [T, 2kd+vd] for the conv kernel
    q, _, v, _, _ = spy.args
    assert q.shape == (T, m.hk, m.dk) and v.shape == (T, m.hv, m.dv)

    base = reference_table()
    neither = OpTable({k: base[k] for k in base.op_ids() if k != "conv.short"})
    with pytest.raises(KeyError, match="mixer.conv"):
        _mixer(neither)
