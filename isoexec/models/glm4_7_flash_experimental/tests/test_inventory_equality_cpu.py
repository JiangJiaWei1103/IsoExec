"""PROOF 1 (L0, CPU): the composed model and the incumbent vocabulary declare the SAME tensors.

``inventory(Model(cfg))`` must equal ``common/vocabulary.py::sub_tensor_table(cfg)`` as an ORDERED
LIST -- names, full logical shapes, held dtypes and ``ShardAxis`` field for field. This is the
decisive test of the port: it says the new composition declares exactly the model the old fold
described, for the real GLM-4.7-Flash geometry and not only for a shrunken stand-in.

A dict comparison would pass on a table whose rows are in a different order, and the order is
load-bearing: it is the order the sharder plans in, the order the checkpoint importer walks and the
order a destination plan is compared in.

ONE ROW MOVES BETWEEN THE TWO HALVES OF THE INVENTORY, AND THE SPLIT IS CHECKED
==============================================================================

``mlp.router.expert_bias`` is a zero-grad PARAMETER on the incumbent and a SYNCED BUFFER on the
component (``weights.py`` sharp edge 2): it steers the top-k selection and never receives a
gradient. Its logical row -- name, shape, fp32, replicated -- is byte for byte the same; what
changes is which half of ``Inventory`` carries it. The comparison below splits the vocabulary by
that membership and checks BOTH halves in order, and then asserts that the two halves account for
every vocabulary row, so nothing is quietly dropped by the split. ``isoexec/nn/tests/
test_moe_inventory_cpu.py`` makes the same split for the same reason; GLM is the first MODEL whose
proofs have to.

Both sides are built from ONE HF dict (``_fixtures``), so the two importers would have to drift the
same way for a case to go quietly wrong. It runs on meta -- no bytes, no device.
"""

from __future__ import annotations

import pytest

from isoexec.common.vocabulary import sub_tensor_table, ties_for
from isoexec.models.glm4_7_flash_experimental import Model
from isoexec.nn import inventory
from isoexec.schema import col, expert, replicated, row

from . import _fixtures as F

CASES = [pytest.param(F.tiny_hf, id="tiny_glm"), pytest.param(F.real_hf, id="glm4_7_flash")]


@pytest.mark.parametrize("hf", CASES)
def test_inventory_equals_the_incumbent_vocabulary(hf):
    cfg, incumbent_cfg = F.configs(hf())
    inv = inventory(Model(cfg))
    want = list(sub_tensor_table(incumbent_cfg).values())
    held_as_buffer = set(inv.buffers)
    params, buffers = [t for t in want if t.name not in held_as_buffer], [t for t in want if t.name in held_as_buffer]
    assert len(params) == len(inv), f"{len(inv)} parameters vs {len(params)}"
    for i, (a, b) in enumerate(zip(list(inv.values()), params)):
        assert a == b, f"row {i}:\n got: {a}\nwant: {b}"
    assert list(inv.values()) == params
    assert list(inv.buffers.values()) == buffers
    # Nothing was lost in the split: every vocabulary row is in exactly one half.
    assert len(want) == len(inv) + len(inv.buffers)
    # And the split is not empty, so the two assertions above are not two spellings of one.
    assert len(inv.buffers) == sum(1 for i in range(cfg.num_layers) if cfg.is_moe_row(i))


@pytest.mark.parametrize("hf", CASES)
def test_ties_and_synced_buffers_agree_with_the_incumbent(hf):
    """The tie is read off parameter IDENTITY; the config side says the same thing from the config.

    GLM-4.7-Flash unties -- the importer pins ``tie_word_embeddings`` to False -- so both sides say
    "no ties", and that is the assertion: a port that accidentally handed the embedding's parameter
    to the head would produce a model with one fewer tensor and the ordered comparison above would
    report it as a length difference rather than as the tie it is.
    """
    cfg, incumbent_cfg = F.configs(hf())
    inv = inventory(Model(cfg))
    assert inv.ties == ties_for(incumbent_cfg) == ()
    assert inv.aliases == ()
    # Exactly one synced buffer per MIXTURE row: the router's correction bias. The dense rows have
    # no router, so they have none.
    assert set(inv.buffers) == {
        f"lm.layers.{i}.mlp.router.expert_bias" for i in range(cfg.num_layers) if cfg.is_moe_row(i)
    }
    from isoexec.sync.weights import DECLARED_SYNCED_BUFFERS

    for fqn in inv.buffers:
        assert any(fqn.endswith(declared) for declared in DECLARED_SYNCED_BUFFERS), fqn


def test_the_real_geometry_is_the_one_the_checkpoint_declares():
    """Guard the guard: name the architecture, so a fixture swap cannot make the proof vacuous."""
    cfg, _ = F.configs(F.real_hf())
    assert (cfg.num_layers, cfg.hidden, cfg.vocab, cfg.padded_vocab) == (47, 2048, 154880, 154880)
    assert (cfg.heads, cfg.q_lora_rank, cfg.kv_lora_rank) == (20, 768, 512)
    assert (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim) == (192, 64, 256)
    assert cfg.head_dim == 256
    assert (cfg.first_k_dense, cfg.dense_intermediate) == (1, 10240)
    assert (cfg.num_experts, cfg.top_k, cfg.expert_intermediate) == (64, 4, 1536)
    assert (cfg.num_shared_experts, cfg.shared_intermediate) == (1, 1536)
    assert (cfg.routed_scale, cfg.rms_eps, cfg.tied_head) == (1.8, 1e-5, False)
    # The lane order the released config does NOT state, supplied by the importer's pinned default.
    assert cfg.rope_style == "interleaved" and "rope_interleave" not in F.real_hf()
    assert cfg.rope_theta == 1000000.0
    # The checkpoint declares an MTP head and this model holds none of it. See model.py, "MTP".
    assert cfg.declared_mtp_depth == 1
    # embed + final_norm + head, one dense row (2 norms + 7 mla + 3 mlp), and 46 mixture rows
    # (2 norms + 7 mla + the router weight + 64 x 3 experts + 3 shared). The 46 correction biases
    # are the other half of the inventory, which is what makes 9445 and 9491 two different numbers.
    inv = inventory(Model(cfg))
    assert len(inv) == 3 + (2 + 7 + 3) + 46 * (2 + 7 + 1 + 64 * 3 + 3) == 9445
    assert len(inv.buffers) == 46
    assert len(inv) + len(inv.buffers) == 9491


def test_the_model_holds_no_mtp_tensor_at_all():
    """GLM's MTP policy, stated as a property of the tree rather than as a comment.

    Qwen3.5 HOLDS its MTP row (``isoexec.nn.Unexecuted`` plus an unexecuted subtree): the tensors
    are in the inventory, sharded and synced, and only the EXECUTION walks skip them. GLM excludes
    the head at import, so there is nothing to skip and nothing to hold -- the difference is visible
    here as the absence of both a ``mtp`` attribute and any row past the last decoder row.
    """
    cfg, incumbent_cfg = F.configs(F.real_hf())
    model = Model(cfg)
    assert not hasattr(model, "mtp")
    assert not [name for name in inventory(model) if name.startswith(f"lm.layers.{cfg.num_layers}")]
    # And the incumbent agrees from the config side: no MTP rows in the layer table either.
    assert incumbent_cfg.mtp is None and len(incumbent_cfg.layers) == cfg.num_layers


def test_the_decoder_has_two_mlp_kinds_and_the_boundary_is_the_checkpoint_s_integer():
    """The row split, read off the tree rather than off a config field beside it."""
    from isoexec.nn import MLP, MoE

    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    kinds = [type(b.mlp).__name__ for b in model.lm.layers]
    assert kinds == ["MLP"] + ["MoE"] * 46
    assert isinstance(model.lm.layers[0].mlp, MLP) and isinstance(model.lm.layers[1].mlp, MoE)
    inv = inventory(model)
    assert "lm.layers.0.mlp.gate" in inv and "lm.layers.0.mlp.router.weight" not in inv
    assert "lm.layers.1.mlp.router.weight" in inv and "lm.layers.1.mlp.gate" not in inv
    # Every row's MIXER is the same, dense row included: GLM has one kind of attention.
    assert {type(b.mixer).__name__ for b in model.lm.layers} == {"LatentAttention"}


def test_the_axes_that_are_easy_to_get_silently_wrong():
    """Rows a uniform declaration would get plausibly wrong, named individually.

    The ordered comparison above already covers them; this says which, so a failure reads as the
    mistake it is instead of as "row 4731 differs".
    """
    cfg, _ = F.configs(F.real_hf())
    inv = inventory(Model(cfg))
    ns = "lm.layers.1.mixer"
    # The two DOWN projections and their gammas are replicated: every rank computes the same latent
    # from the same bytes, so neither gamma is sum_over_tp -- unlike a per-head q/k norm, which is.
    assert inv[f"{ns}.q_down"].shard == replicated() and inv[f"{ns}.q_down"].shape == (768, 2048)
    assert inv[f"{ns}.q_norm"].shard == replicated() and inv[f"{ns}.q_norm"].shape == (768,)
    assert inv[f"{ns}.kv_norm"].shard == replicated() and inv[f"{ns}.kv_norm"].shape == (512,)
    # kv_down writes [c_kv | k_pe] concatenated -- ONE tensor, not a k and a v projection.
    assert inv[f"{ns}.kv_down"].shape == (512 + 64, 2048) and inv[f"{ns}.kv_down"].shard == replicated()
    # The two UP projections split by whole query heads; the unit count is what refuses tp=4 on a
    # 2-head model and tp>20 here.
    assert inv[f"{ns}.q_up"].shard == col(units=20) and inv[f"{ns}.q_up"].shape == (20 * 256, 768)
    assert inv[f"{ns}.kv_up"].shard == col(units=20) and inv[f"{ns}.kv_up"].shape == (20 * (192 + 256), 512)
    # The out projection contracts the VALUE head axis, which is 256 wide and not 192.
    assert inv[f"{ns}.o"].shard == row() and inv[f"{ns}.o"].shape == (2048, 20 * 256)
    # The router is bf16 upstream and HELD fp32, because the top-k boundary is a decision; the
    # correction bias is fp32 for the same reason, and is the one row that is a buffer.
    assert inv["lm.layers.1.mlp.router.weight"].dtype == "fp32"
    assert inv["lm.layers.1.mlp.router.weight"].shard == replicated()
    assert inv.buffers["lm.layers.1.mlp.router.expert_bias"].dtype == "fp32"
    assert inv.buffers["lm.layers.1.mlp.router.expert_bias"].shape == (64,)
    # An expert's first partition is by expert id; the split inside it only exists at ETP > 1.
    assert inv["lm.layers.1.mlp.experts.63.down"].shard == expert()
    # The shared expert is ordinary column/row parallel -- and carries NO gate on this family.
    assert inv["lm.layers.1.mlp.shared.gate"].shard == col()
    assert inv["lm.layers.1.mlp.shared.down"].shard == row()
    assert "lm.layers.1.mlp.shared.expert_gate" not in inv
    # No vocabulary padding on this family: the head is exactly the checkpoint's vocabulary.
    assert inv["lm.head.weight"].shape == (154880, 2048)


def test_construction_is_global_shaped_on_meta_and_allocates_nothing():
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert tuple(model.lm.embed.weight.shape) == (154880, 2048)
    assert len(model.lm.layers) == 47
    assert len(model.lm.layers[1].mlp.experts) == 64
    assert model.lm.layers[1].mlp.ep_range is None
    assert all(c.site is None for c in model.modules() if hasattr(c, "site"))
