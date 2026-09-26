"""What ``trainer_op_table`` BINDS for a given config choice, and what the bound callable computes.

These two stood in ``schema/tests/test_closed_choices_cpu.py``, whose subject is the opposite one: that a
foreign config value refuses, at construction and at the JSON boundary. A config value that is
ADMITTED and then selects a particular impl is a statement about the host table, not about the
schema's closed choices, and asserting it from under ``schema/`` also made that package import
``isoexec/tests/incumbent/`` and ``runtimes/`` -- the ``schema -> common`` tier edge with a test's name on it, which
``checks/lint.py`` now forbids outright.
"""

import dataclasses

import pytest

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import Attn


@pytest.fixture(autouse=True)
def _reference_arm(monkeypatch):
    """Pin the non-accelerator arch, because THAT is the arm these two tests are about.

    Both assert the EAGER impl a convention selects -- ``eager_swish`` for a swish gate,
    ``eager_torch_rms`` for a plain norm -- and check the bound callable against the plain-torch
    statement of the same arithmetic. On an accelerator ``trainer_op_table`` ends in
    ``bind_arch_impls`` and those sites bind the sm90 recipes instead, which are a different
    rounding schedule and not what is asserted here. So the arm is stated rather than left to the
    host: without this the file passes on a CPU box and is a different subject on the 8xH100 node.

    It also removes an ACCIDENT. The tiny synthetic configs carry a 32-wide gated norm, and
    ``norms_sm90`` recipe v1 has no forward for it, so on sm90 the table refuses outright -- which
    is correct behaviour and is proved where it belongs, beside the accelerator resolvers. The swish
    test below only escaped it by rewriting ``cfg.layers`` down to one attention row, which happens
    to drop the offending width; that is not a subject anybody stated, and it is not what keeps
    these assertions true.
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
