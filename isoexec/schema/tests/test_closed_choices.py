"""Foreign config values refuse at construction as well as at the JSON boundary."""

import dataclasses
import json

import pytest

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import (
    Attn,
    Mlp,
    Mtp,
    config_from_json,
    config_json,
)


@pytest.mark.parametrize("field,value", [("activation", "gelu"), ("routing", "sigmoid_topk")])
def test_unsupported_mlp_choice_refuses_at_construction(field, value):
    with pytest.raises(ValueError, match=field):
        Mlp(intermediate_size=64, **{field: value})


def test_unsupported_mtp_projection_and_removed_chaining_refuse():
    with pytest.raises(ValueError, match="proj"):
        Mtp(depth=1, proj="separate_e_h")
    with pytest.raises(TypeError, match="chaining"):
        Mtp(depth=1, chaining="parallel")


def test_json_cannot_construct_an_unsupported_activation():
    cfg = tiny_configs()["tiny_dense"]
    doc = json.loads(config_json(cfg))
    doc["layers"][0][1]["activation"] = "gelu"
    with pytest.raises(ValueError, match="activation"):
        config_from_json(json.dumps(doc))


def test_shipped_swish_attention_constructs_and_binds_its_registered_function():
    import torch
    import torch.nn.functional as F

    from isoexec.common.attention import Attention
    from isoexec.runtimes.eager.host import trainer_op_table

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

    from isoexec.runtimes.eager.host import trainer_op_table

    cfg = dataclasses.replace(tiny_configs()["tiny_dense"], norm="rms")
    table = trainer_op_table(cfg)
    x = torch.arange(32, dtype=torch.float32, device="cpu").reshape(2, 16)
    w = torch.full((16,), 0.25, dtype=x.dtype, device=x.device)
    for op in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"):
        assert table[op].impl_id == "eager_torch_rms"
        assert torch.equal(table[op].fn(x, w, cfg.rms_eps), F.rms_norm(x, (16,), w, cfg.rms_eps))
