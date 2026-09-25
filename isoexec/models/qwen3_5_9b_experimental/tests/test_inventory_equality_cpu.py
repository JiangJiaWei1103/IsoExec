"""PROOF 1 (L0, CPU): the composed model and the incumbent vocabulary declare the SAME tensors.

``inventory(Model(cfg))`` must equal ``common/vocabulary.py::sub_tensor_table(cfg)`` as an ORDERED
LIST -- names, full logical shapes, held dtypes and ``ShardAxis`` field for field. This is the
decisive test of the port: it says the new composition declares exactly the model the old fold
described, for the real Qwen3.5-9B geometry and not only for a shrunken stand-in. 499 rows.

A dict comparison would pass on a table whose rows are in a different order, and the order is
load-bearing: it is the order the sharder plans in, the order the checkpoint importer walks and the
order a destination plan is compared in.

Both sides are built from ONE HF dict (``_fixtures``), so the two importers would have to drift the
same way for a case to go quietly wrong. It runs on meta -- no bytes, no device.

This folder writes no ``model.py``, so what is under test here is the FAMILY model driven by THIS
checkpoint's config: whether ``build_mlp``'s dense arm, at the 9B's own widths, declares the
tensors the incumbent's dense layer table declares. That is the question no other folder's proofs
answer, and it is the reason a Tier-0 folder still carries this file.
"""

from __future__ import annotations

import pytest

from isoexec.common.vocabulary import sub_tensor_table, ties_for
from isoexec.models.qwen3_5_9b_experimental import Model
from isoexec.nn import inventory
from isoexec.schema import col, replicated, row

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_dense"), pytest.param(F.real_hf, id="qwen3_5_9b")]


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

    Qwen3.5-9B unties, so both sides say "no ties" -- and that is the assertion, because a port that
    accidentally handed the embedding's parameter to the head would produce a model with one fewer
    tensor and the ordered comparison above would report it as a length difference rather than as
    the tie it is.
    """
    cfg, incumbent_cfg = F.configs(hf())
    inv = inventory(Model(cfg))
    assert inv.ties == ties_for(incumbent_cfg) == ()
    assert inv.aliases == ()
    # A dense row has no router at all, so nothing travels as a synced buffer -- where the
    # 35B-A3B's mixture would at least have had a routing to ask the question of.
    assert dict(inv.buffers) == {}


def test_the_real_geometry_is_the_one_the_checkpoint_declares():
    """Guard the guard: name the architecture, so a fixture swap cannot make the proof vacuous."""
    cfg, _ = F.configs(F.real_hf())
    assert (cfg.num_layers, cfg.hidden, cfg.vocab, cfg.padded_vocab) == (32, 4096, 248320, 248320)
    assert cfg.layer_types.count("full_attention") == 8 and cfg.layer_types.count("linear_attention") == 24
    assert cfg.layer_types[:4] == ("linear_attention",) * 3 + ("full_attention",)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (16, 4, 256)
    assert (cfg.key_heads, cfg.value_heads, cfg.key_head_dim, cfg.value_head_dim) == (16, 32, 128, 128)
    assert (cfg.mtp_depth, cfg.tied_head, cfg.rms_eps) == (1, False, 1e-6)
    assert (cfg.partial_rotary, cfg.mrope_section, cfg.mrope_interleaved) == (0.25, (11, 11, 10), True)
    # The gate is SIGMOID here and swish on the 27B; it is read from the checkpoint either way.
    assert cfg.out_gate == "sigmoid"
    # ... and the delta that makes this the 9B and not the 35B-A3B: one dense SwiGLU per row.
    assert not cfg.is_moe
    assert (cfg.intermediate, cfg.num_experts, cfg.top_k, cfg.shared_intermediate) == (12288, 0, 0, 0)
    # 24 GDN mixers x 11 + 8 attention mixers x 7 + 32 rows x (2 norms + 3 dense mlp), plus the
    # MTP row (4 glue + a mirrored ATTENTION mixer's 7 + its own 5), plus embed/final_norm/head.
    assert len(inventory(Model(cfg))) == 24 * 11 + 8 * 7 + 32 * 5 + (4 + 7 + 5) + 3 == 499


def test_every_row_holds_a_dense_mlp_and_no_mixture_tensor_anywhere():
    """The 9B's whole delta from the base member, stated as a property of the tree.

    A port that had reached for ``MoE`` -- the MLP the family's other member takes -- would still
    build, still place and still run; it would declare a router, 256 expert triples and a shared
    expert this checkpoint does not ship, and the ordered comparison above would report it as a
    length difference rather than as the wrong MLP kind it is.
    """
    from isoexec.nn import MLP, MoE

    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    assert {type(b.mlp).__name__ for b in model.lm.layers} == {"MLP"}
    assert all(isinstance(b.mlp, MLP) and not isinstance(b.mlp, MoE) for b in model.lm.layers)
    inv = inventory(model)
    assert not [name for name in inv if ".mlp.router" in name or ".mlp.experts" in name or ".mlp.shared" in name]
    # And the MTP row, which MIRRORS the last decoder row, mirrors its dense MLP too.
    assert isinstance(model.mtp[0].layers.mlp, MLP)
    assert "mtp.0.layers.mlp.gate" in inv


def test_the_axes_that_are_easy_to_get_silently_wrong():
    """Rows a uniform declaration would get plausibly wrong, named individually.

    The ordered comparison above already covers them; this says which, so a failure reads as the
    mistake it is instead of as "row 173 differs".
    """
    cfg, _ = F.configs(F.real_hf())
    inv = inventory(Model(cfg))
    gdn, attn = "lm.layers.0.mixer", "lm.layers.3.mixer"
    # conv_w: the q|k|v channel concat, and q/k count KEY heads while v counts VALUE heads.
    assert inv[f"{gdn}.conv_w"].shard == col(segments=((2048, 16), (2048, 16), (4096, 32)))
    assert inv[f"{gdn}.conv_w"].shape == (2 * 2048 + 4096, 1, 4)
    # the gated out-norm gamma: replicated, but applied per sharded value head, so its grads sum.
    assert inv[f"{gdn}.out_norm"].shard == replicated(reduce="sum_over_tp")
    # A_log is fp32 upstream and HELD bf16 (the family weights.py sharp edge 3).
    assert (inv[f"{gdn}.A_log"].dtype, inv[f"{gdn}.dt_bias"].dtype) == ("bf16", "bf16")
    # the attention o_proj contracts the head axis; q/k/v split by their own head counts. The 9B
    # has FOUR kv heads where the 35B-A3B has two, which is exactly the unit count a below-granule
    # TP policy answers on.
    assert inv[f"{attn}.o"].shard == row()
    assert inv[f"{attn}.k"].shard == col(units=4) and inv[f"{attn}.q"].shard == col()
    # the dense MLP: fc1 by output rows, fc2 by the dim it contracts, no unit granule on either.
    assert inv["lm.layers.0.mlp.gate"].shard == col() and inv["lm.layers.0.mlp.up"].shard == col()
    assert inv["lm.layers.0.mlp.down"].shard == row()
    assert inv["lm.layers.0.mlp.gate"].shape == (12288, 4096)
    assert inv["lm.layers.0.mlp.down"].shape == (4096, 12288)
    # the MTP row mirrors the LAST decoder row, which is a full-attention row.
    assert "mtp.0.layers.mixer.q_norm" in inv and "mtp.0.layers.mixer.conv_w" not in inv
    assert inv["mtp.0.proj.weight"].shape == (4096, 8192)


def test_construction_is_global_shaped_on_meta_and_allocates_nothing():
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert tuple(model.lm.embed.weight.shape) == (248320, 4096)
    assert tuple(model.lm.head.weight.shape) == (248320, 4096)
    assert len(model.lm.layers) == 32
    assert all(c.site is None for c in model.modules() if hasattr(c, "site"))
