"""PROOF 1 (L0, CPU): the composed model and the incumbent vocabulary declare the SAME tensors.

The driver and the two shared cases are :mod:`isoexec.models.tests._ported_inventory`.

It needs no placement at all, which is why it is unaffected by the plain-``rms`` resolution gap
(``test_resolved_ops_cpu.py``): what a model DECLARES is a question about construction.
"""

from __future__ import annotations

import pytest

from isoexec.models.mimo_7b_experimental import Model
from isoexec.models.tests._ported_inventory import (  # noqa: F401  (the cases this folder owes)
    test_inventory_equals_the_incumbent_vocabulary,
    test_ties_and_synced_buffers_agree_with_the_incumbent,
)
from isoexec.nn import inventory
from isoexec.schema import col, replicated, row

from . import _fixtures as F

FIXTURES = F
MODEL = Model


@pytest.fixture(params=[pytest.param("tiny_hf", id="tiny_mimo"), pytest.param("real_hf", id="mimo_7b_rl")])
def hf(request):
    """This folder's two checkpoints, which both shared cases run against."""
    return getattr(F, request.param)()


def test_the_real_geometry_is_the_one_the_checkpoint_declares():
    """Guard the guard: name the architecture, so a fixture swap cannot make the proof vacuous."""
    cfg, _ = F.configs(F.real_hf())
    assert (cfg.num_layers, cfg.hidden, cfg.vocab, cfg.padded_vocab) == (36, 4096, 151680, 151680)
    assert (cfg.heads, cfg.kv_heads, cfg.head_dim) == (32, 8, 128)
    assert (cfg.intermediate, cfg.rope_theta, cfg.rms_eps) == (11008, 640000.0, 1e-5)
    assert (cfg.qkv_bias, cfg.tied_head) == (True, False)
    # The checkpoint declares an MTP head and this model holds none of it. See model.py, "MTP".
    assert cfg.declared_mtp_depth == 1
    # 36 rows x (2 norms + q,k,v + 3 biases + o + 3 mlp) + embed + final_norm + head.
    assert len(inventory(Model(cfg))) == 36 * 12 + 3 == 435


def test_the_model_holds_no_mtp_tensor_at_all():
    """MiMo's MTP policy, stated as a property of the tree rather than as a comment.

    Qwen3.5 HOLDS its MTP row (``isoexec.nn.Unexecuted`` plus an unexecuted subtree): the tensors
    are in the inventory, sharded and synced, and only the EXECUTION walks skip them. MiMo excludes
    the head at import, so there is nothing to skip and nothing to hold -- the difference is visible
    here as the absence of both a ``mtp`` attribute and any ``mtp.*`` logical name.
    """
    cfg, incumbent_cfg = F.configs(F.real_hf())
    model = Model(cfg)
    assert not hasattr(model, "mtp")
    assert [name for name in inventory(model) if name.startswith("mtp")] == []
    # And the incumbent agrees from the config side: no MTP rows in the layer table either.
    assert incumbent_cfg.mtp is None and len(incumbent_cfg.layers) == cfg.num_layers


def test_the_axes_that_are_easy_to_get_silently_wrong():
    """Four rows a uniform declaration would get plausibly wrong, named individually.

    The ordered comparison above already covers them; this says which four, so a failure reads as
    the mistake it is instead of as "row 173 differs".
    """
    cfg, _ = F.configs(F.real_hf())
    inv = inventory(Model(cfg))
    ns = "lm.layers.0.mixer"
    # k/v split by their own KV head count, not by the query head count. At tp > kv_heads the unit
    # count is what makes the below-granule policy answerable at all.
    assert inv[f"{ns}.q"].shard == col() and inv[f"{ns}.k"].shard == col(units=8)
    assert inv[f"{ns}.v"].shard == col(units=8)
    # A BIAS travels with the rows of the projection it is added to -- the Qwen folder has no case
    # for this, because no Qwen3.5 row is biased.
    assert inv[f"{ns}.q_bias"].shard == col() and inv[f"{ns}.q_bias"].shape == (32 * 128,)
    assert inv[f"{ns}.k_bias"].shard == col(units=8) and inv[f"{ns}.k_bias"].shape == (8 * 128,)
    assert inv[f"{ns}.v_bias"].shard == col(units=8)
    # The out projection contracts the head axis.
    assert inv[f"{ns}.o"].shard == row() and inv[f"{ns}.o"].shape == (4096, 32 * 128)
    # A row with no q/k norm and no output gate declares neither tensor.
    assert f"{ns}.q_norm" not in inv and f"{ns}.gate" not in inv
    # The dense MLP is three tensors and nothing is stacked or packed.
    assert inv["lm.layers.0.mlp.gate"].shard == col() and inv["lm.layers.0.mlp.down"].shard == row()
    assert "lm.layers.0.mlp.router.weight" not in inv
    # Every gamma is replicated and bf16 -- the plain-gamma convention changes the VALUE, never the
    # storage, which is why no dtype or axis here distinguishes MiMo from Qwen3.5.
    assert inv["lm.final_norm.weight"].shard == replicated()
    assert {t.dtype for t in inv.values()} == {"bf16"}


def test_construction_is_global_shaped_on_meta_and_allocates_nothing():
    cfg, _ = F.configs(F.real_hf())
    model = Model(cfg)
    assert {p.device.type for p in model.parameters()} == {"meta"}
    assert tuple(model.lm.embed.weight.shape) == (151680, 4096)
    assert tuple(model.lm.head.weight.shape) == (151680, 4096)
    assert len(model.lm.layers) == 36
    assert all(c.site is None for c in model.modules() if hasattr(c, "site"))
