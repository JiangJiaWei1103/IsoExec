"""PROOF 1 (L0, CPU): the composed model and the incumbent vocabulary declare the SAME tensors.

The driver and the two shared cases are :mod:`isoexec.models.tests._ported_inventory`. The real
27B is 979 rows.

The 27B's numerics delta is INVISIBLE here, on purpose: a swish gate and a sigmoid gate read the
same ``gate`` tensor, at the same shape, in the same dtype, on the same shard axis. That is exactly
why the gate cannot be proved by an inventory and has to be proved where it is executed -- and it
is why a model that ran the wrong one would pass every case in this file.
"""

from __future__ import annotations

import pytest

from isoexec.models.qwen3_6_27b_experimental import Model
from isoexec.models.tests._ported_inventory import (  # noqa: F401  (the cases this folder owes)
    test_inventory_equals_the_incumbent_vocabulary,
    test_ties_and_synced_buffers_agree_with_the_incumbent,
)
from isoexec.nn import inventory
from isoexec.schema import col, replicated, row

from . import _fixtures as F

FIXTURES = F
MODEL = Model


@pytest.fixture(
    params=[pytest.param("tiny_hf", id="tiny_dense_swish"), pytest.param("real_hf", id="qwen3_6_27b")]
)
def hf(request):
    """This folder's two checkpoints, which both shared cases run against."""
    return getattr(F, request.param)()


def test_the_real_geometry_is_the_one_the_checkpoint_declares():
    """Guard the guard: name the architecture, so a fixture swap cannot make the proof vacuous."""
    cfg, _ = F.configs(F.real_hf())
    assert (cfg.num_layers, cfg.hidden, cfg.vocab, cfg.padded_vocab) == (64, 5120, 248320, 248320)
    assert cfg.layer_types.count("full_attention") == 16 and cfg.layer_types.count("linear_attention") == 48
    assert cfg.layer_types[:4] == ("linear_attention",) * 3 + ("full_attention",)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (24, 4, 256)
    assert (cfg.key_heads, cfg.value_heads, cfg.key_head_dim, cfg.value_head_dim) == (16, 48, 128, 128)
    assert (cfg.mtp_depth, cfg.tied_head, cfg.rms_eps) == (1, False, 1e-6)
    assert (cfg.partial_rotary, cfg.mrope_section, cfg.mrope_interleaved) == (0.25, (11, 11, 10), True)
    assert not cfg.is_moe
    assert (cfg.intermediate, cfg.num_experts, cfg.top_k, cfg.shared_intermediate) == (17408, 0, 0, 0)
    # THE delta, read from the checkpoint and carried on the config it produced.
    assert cfg.out_gate == "swish"
    # 48 GDN mixers x 11 + 16 attention mixers x 7 + 64 rows x (2 norms + 3 dense mlp), plus the
    # MTP row (4 glue + a mirrored ATTENTION mixer's 7 + its own 5), plus embed/final_norm/head.
    assert len(inventory(Model(cfg))) == 48 * 11 + 16 * 7 + 64 * 5 + (4 + 7 + 5) + 3 == 979


def test_the_swish_gate_is_invisible_to_the_inventory_and_that_is_the_finding():
    """The 9B and the 27B declare the same tensors per row; only the FUNCTION differs.

    Stated as an assertion rather than left implicit, because it is the reason this folder cannot
    stop at PROOF 1: two models whose gate tensors are identical in name, shape, dtype and axis
    compute different logprobs, so nothing an inventory can see distinguishes a correct 27B from a
    27B running Qwen3.5's gate.
    """
    from isoexec.models.qwen3_5_9b_experimental.tests import _fixtures as NineB

    swish_cfg, _ = F.configs(F.tiny_hf())
    sigmoid_cfg, _ = NineB.configs(NineB.tiny_hf())
    assert (swish_cfg.out_gate, sigmoid_cfg.out_gate) == ("swish", "sigmoid")
    swish_inv, sigmoid_inv = inventory(Model(swish_cfg)), inventory(Model(sigmoid_cfg))
    assert list(swish_inv.values()) == list(sigmoid_inv.values())
    assert swish_inv["lm.layers.3.mixer.gate"] == sigmoid_inv["lm.layers.3.mixer.gate"]
    # The two configs are otherwise the same checkpoint, so the ONLY field that differs is the gate.
    import dataclasses

    delta = {
        field.name
        for field in dataclasses.fields(swish_cfg)
        if getattr(swish_cfg, field.name) != getattr(sigmoid_cfg, field.name)
    }
    assert delta == {"out_gate"}


def test_the_axes_that_are_easy_to_get_silently_wrong():
    """Rows a uniform declaration would get plausibly wrong, named individually."""
    cfg, _ = F.configs(F.real_hf())
    inv = inventory(Model(cfg))
    gdn, attn = "lm.layers.0.mixer", "lm.layers.3.mixer"
    # conv_w: the q|k|v channel concat. The 27B's 48 VALUE heads against 16 key heads is the widest
    # segment mismatch in the family, so a uniform column split cuts two of the three boundaries
    # in the wrong place here more visibly than anywhere else.
    assert inv[f"{gdn}.conv_w"].shard == col(segments=((2048, 16), (2048, 16), (6144, 48)))
    assert inv[f"{gdn}.conv_w"].shape == (2 * 2048 + 6144, 1, 4)
    assert inv[f"{gdn}.out_norm"].shard == replicated(reduce="sum_over_tp")
    assert (inv[f"{gdn}.A_log"].dtype, inv[f"{gdn}.dt_bias"].dtype) == ("bf16", "bf16")
    # The output gate is a full q-width projection and splits by query heads, like q itself.
    assert inv[f"{attn}.gate"].shard == col() and inv[f"{attn}.gate"].shape == (24 * 256, 5120)
    assert inv[f"{attn}.o"].shard == row()
    assert inv[f"{attn}.k"].shard == col(units=4) and inv[f"{attn}.q"].shard == col()
    assert inv["lm.layers.0.mlp.gate"].shape == (17408, 5120)
    assert inv["lm.layers.0.mlp.down"].shard == row()
    assert "mtp.0.layers.mixer.q_norm" in inv and "mtp.0.layers.mixer.conv_w" not in inv
    assert inv["mtp.0.proj.weight"].shape == (5120, 10240)


def test_construction_is_global_shaped_on_meta_and_allocates_nothing():
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert tuple(model.lm.embed.weight.shape) == (248320, 5120)
    assert tuple(model.lm.head.weight.shape) == (248320, 5120)
    assert len(model.lm.layers) == 64
    assert all(c.site is None for c in model.modules() if hasattr(c, "site"))
