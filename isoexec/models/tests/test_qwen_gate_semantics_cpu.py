"""Checkpoint gate fields select GDN normalization, independently of full attention."""

import copy

import pytest
import torch
import torch.nn.functional as F

from isoexec.models.common.qwen3_5_config import import_hf
from isoexec.models.common.qwen3_5_model import Model
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
from isoexec.models.dialect import DialectError
from isoexec.nn import Attention, GDN
from isoexec.ops.table import OpTable


@pytest.mark.parametrize("raw_gate,activation", [("swish", "silu"), ("silu", "silu")])
def test_gdn_gate_and_attention_gate_have_distinct_config_and_operation_owners(raw_gate, activation):
    raw = copy.deepcopy(TINY_DENSE_HF)
    raw["text_config"]["output_gate_type"] = raw_gate
    raw["text_config"]["mtp_num_hidden_layers"] = 0
    cfg = import_hf(raw)
    model = Model(cfg)
    attention = model.layers[3].mixer
    assert isinstance(attention, Attention)
    assert cfg.out_gate == attention.out_gate == "sigmoid"
    gdn = model.layers[0].mixer
    assert isinstance(gdn, GDN)
    assert gdn.output_activation == cfg.gdn_out_gate == activation
    bound = OpTable(mode="reference").bind("norms.gated_out", site="test.gdn.norm",
                                           convention=gdn.out_norm_convention,
                                           facts={"width": 4, "activation": activation})
    x = torch.tensor([[[1., -2., 3., -4.]]])
    z = torch.tensor([[[-2., -1., 1., 2.]]])
    w = torch.tensor([.25, -.5, .75, -.25])
    gate = F.silu(z) if activation == "silu" else z.sigmoid()
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + w) * gate
    torch.testing.assert_close(bound.fn(x, z, w, 1e-6), expected.flatten(1))


def test_qwen_rejects_a_checkpoint_gate_outside_the_shared_hf_native_profile():
    raw = copy.deepcopy(TINY_DENSE_HF)
    raw["text_config"]["output_gate_type"] = "sigmoid"
    with pytest.raises(DialectError, match="not representable"):
        import_hf(raw)


def test_production_gdn_refuses_a_gate_the_selected_kernel_does_not_implement(monkeypatch):
    from isoexec.ops.norms import resolve as norms

    monkeypatch.setattr(norms, "kernel_package", lambda *args, **kwargs: "unused")
    monkeypatch.setattr(norms, "integration", lambda *args: None)
    with pytest.raises(RuntimeError, match="SiLU only"):
        norms.resolve("norms.gated_out", site="gdn.norm", convention="gated_rms_zero_centered",
                      width=128, activation="sigmoid")
