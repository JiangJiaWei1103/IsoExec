"""Check reference binding selection and arithmetic for admitted configuration choices."""

import dataclasses

import pytest

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import Attn


@pytest.fixture(autouse=True)
def _reference_arm(monkeypatch):
    """Pin reference selection to test eager gate and norm arithmetic. The tiny norm width is
    unsupported by the SM90 recipe.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)


def test_shipped_swish_attention_constructs_and_binds_its_registered_function():
    import torch
    import torch.nn.functional as F

    from isoexec.tests.incumbent.attention import Attention
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    cfg = tiny_configs()["tiny_dense"]
    attn = next(m for m, _ in cfg.layers if isinstance(m, Attn))
    attn = dataclasses.replace(attn, out_gate="swish")
    cfg = dataclasses.replace(cfg, layers=((attn, cfg.layers[0][1]),))
    table = trainer_op_table(cfg)
    module = Attention(cfg, attn, "lm.layers.0.mixer", table, device="meta")
    assert table["attention.gate"].impl_id == "eager_swish"
    o = torch.arange(24, dtype=torch.float32, device="cpu").reshape(2, 3, 4).to(torch.bfloat16)
    g = (o - 12) / 7
    assert torch.equal(module.attn_gate(o, g), (o.float() * F.silu(g.float())).to(o.dtype))


def test_plain_norm_binds_plain_gamma_without_zero_centering():
    import torch
    import torch.nn.functional as F

    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    cfg = dataclasses.replace(tiny_configs()["tiny_dense"], norm="rms")
    table = trainer_op_table(cfg)
    x = torch.arange(32, dtype=torch.float32, device="cpu").reshape(2, 16)
    w = torch.full((16,), 0.25, dtype=x.dtype, device=x.device)
    for op in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"):
        assert table[op].impl_id == "eager_torch_rms"
        assert torch.equal(table[op].fn(x, w, cfg.rms_eps), F.rms_norm(x, (16,), w, cfg.rms_eps))
