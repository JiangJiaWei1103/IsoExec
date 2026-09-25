"""PROOF 1 (L0, CPU): the composed model and the incumbent vocabulary declare the SAME tensors.

``inventory(Model(cfg))`` must equal ``common/vocabulary.py::sub_tensor_table(cfg)`` as an ORDERED
LIST -- names, full logical shapes, held dtypes and ``ShardAxis`` field for field. This is the
decisive test of the port: it says the new composition declares exactly the model the old fold
described, for the real Qwen3.5-35B-A3B geometry and not only for a shrunken stand-in.

A dict comparison would pass on a table whose rows are in a different order, and the order is
load-bearing: it is the order the sharder plans in, the order the checkpoint importer walks and the
order a destination plan is compared in.

Both sides are built from ONE HF dict (``_fixtures``), so the two importers would have to drift the
same way for a case to go quietly wrong. It runs on meta -- no bytes, no device -- and the real
config costs under a second.
"""

from __future__ import annotations

import pytest

from isoexec.common.vocabulary import sub_tensor_table, ties_for
from isoexec.models.qwen3_5_35b_experimental import Model
from isoexec.nn import inventory
from isoexec.schema import col, expert, replicated, row

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_moe"), pytest.param(F.real_hf, id="qwen3_5_35b_a3b")]


@pytest.mark.parametrize("hf", CASES)
def test_inventory_equals_the_incumbent_vocabulary(hf):
    cfg, incumbent_cfg = F.configs(hf())
    got = list(inventory(Model(cfg)).values())
    want = list(sub_tensor_table(incumbent_cfg).values())
    assert len(got) == len(want), f"{len(got)} tensors vs {len(want)}"
    for i, (a, b) in enumerate(zip(got, want)):
        assert a == b, f"row {i}:\n got: {a}\nwant: {b}"
    assert got == want


@pytest.mark.parametrize("hf", CASES)
def test_ties_and_synced_buffers_agree_with_the_incumbent(hf):
    """The tie is read off parameter IDENTITY; the config side says the same thing from the config.

    Qwen3.5-35B-A3B unties, so both sides say "no ties" -- and that is the assertion, because a
    port that accidentally handed the embedding's parameter to the head would produce a model with
    one fewer tensor and the ordered comparison above would report it as a length difference rather
    than as the tie it is.
    """
    cfg, incumbent_cfg = F.configs(hf())
    inv = inventory(Model(cfg))
    assert inv.ties == ties_for(incumbent_cfg) == ()
    assert inv.aliases == ()
    # softmax_renorm routing ships no correction bias, so nothing travels as a synced buffer.
    assert dict(inv.buffers) == {}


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
