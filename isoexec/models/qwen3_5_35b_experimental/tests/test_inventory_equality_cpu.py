"""PROOF 1 (L0, CPU): the composed model and the incumbent vocabulary declare the SAME tensors.

The driver and the two shared cases are :mod:`isoexec.models.tests._ported_inventory`. The real
config runs on meta and costs under a second.
"""

from __future__ import annotations

import pytest

from isoexec.models.qwen3_5_35b_experimental import Model
from isoexec.models.tests._ported_inventory import (  # noqa: F401  (the cases this folder owes)
    test_inventory_equals_the_incumbent_vocabulary,
    test_ties_and_synced_buffers_agree_with_the_incumbent,
)
from isoexec.nn import inventory
from isoexec.schema import col, expert, replicated, row

from . import _fixtures as F

FIXTURES = F
MODEL = Model


@pytest.fixture(
    params=[pytest.param("tiny_hf", id="tiny_moe"), pytest.param("real_hf", id="qwen3_5_35b_a3b")]
)
def hf(request):
    """This folder's two checkpoints, which both shared cases run against."""
    return getattr(F, request.param)()


def test_the_real_geometry_is_the_one_the_checkpoint_declares():
    """Guard the guard: name the architecture, so a fixture swap cannot make the proof vacuous."""
    cfg, _ = F.configs(F.real_hf())
    assert (cfg.num_layers, cfg.hidden, cfg.vocab, cfg.padded_vocab) == (40, 2048, 248320, 248320)
    assert cfg.layer_types.count("full_attention") == 10 and cfg.layer_types.count("linear_attention") == 30
    assert cfg.layer_types[:4] == ("linear_attention",) * 3 + ("full_attention",)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (16, 2, 256)
    assert (cfg.key_heads, cfg.value_heads, cfg.key_head_dim, cfg.value_head_dim) == (16, 32, 128, 128)
    assert cfg.is_moe
    assert (cfg.num_experts, cfg.top_k, cfg.intermediate, cfg.shared_intermediate) == (256, 8, 512, 512)
    assert (cfg.mtp_depth, cfg.tied_head, cfg.rms_eps) == (1, False, 1e-6)
    assert (cfg.partial_rotary, cfg.mrope_section, cfg.mrope_interleaved) == (0.25, (11, 11, 10), True)


def test_the_axes_that_are_easy_to_get_silently_wrong():
    """Four rows a uniform declaration would get plausibly wrong, named individually.

    The ordered comparison above already covers them; this says which four, so a failure reads as
    the mistake it is instead of as "row 1473 differs".
    """
    cfg, _ = F.configs(F.real_hf())
    inv = inventory(Model(cfg))
    gdn, attn = "lm.layers.0.mixer", "lm.layers.3.mixer"
    # conv_w: the q|k|v channel concat, and q/k count KEY heads while v counts VALUE heads.
    assert inv[f"{gdn}.conv_w"].shard == col(segments=((2048, 16), (2048, 16), (4096, 32)))
    assert inv[f"{gdn}.conv_w"].shape == (2 * 2048 + 4096, 1, 4)
    # the gated out-norm gamma: replicated, but applied per sharded value head, so its grads sum.
    assert inv[f"{gdn}.out_norm"].shard == replicated(reduce="sum_over_tp")
    # A_log is fp32 upstream and HELD bf16 (weights.py sharp edge 3).
    assert (inv[f"{gdn}.A_log"].dtype, inv[f"{gdn}.dt_bias"].dtype) == ("bf16", "bf16")
    # the router is bf16 upstream and HELD fp32, because the top-k boundary is a decision.
    assert inv["lm.layers.0.mlp.router.weight"].dtype == "fp32"
    assert inv["lm.layers.0.mlp.router.weight"].shard == replicated()
    # an expert's first partition is by expert id; the split inside it only exists at ETP > 1.
    assert inv["lm.layers.0.mlp.experts.255.down"].shard == expert()
    # the attention o_proj contracts the head axis; q/k/v split by their own head counts.
    assert inv[f"{attn}.o"].shard == row()
    assert inv[f"{attn}.k"].shard == col(units=2) and inv[f"{attn}.q"].shard == col()
    # the MTP row mirrors the LAST decoder row, which is a full-attention row.
    assert "mtp.0.layers.mixer.q_norm" in inv and "mtp.0.layers.mixer.conv_w" not in inv
    assert inv["mtp.0.proj.weight"].shape == (2048, 4096)


def test_construction_is_global_shaped_on_meta_and_allocates_nothing():
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    assert {p.device.type for p in model.parameters()} == {"meta"}
    # GLOBAL shapes and the GLOBAL expert count: placement is what narrows either.
    assert tuple(model.lm.embed.weight.shape) == (248320, 2048)
    assert len(model.lm.layers[0].mlp.experts) == 256
    assert model.lm.layers[0].mlp.ep_range is None
    assert all(c.site is None for c in model.modules() if hasattr(c, "site"))
