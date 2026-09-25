"""L0 (CPU): a latent-attention component becomes an MLA row the engines can bind.

WHY THIS FILE EXISTS

The engine row adapter used to refuse a latent-attention mixer by falling through an ``isinstance``
test against ``isoexec.nn``, and said so in as many words: "a latent-attention (MLA) row has no
component yet, so a checkpoint with one runs on the Stack tier until it does". Both halves of that
sentence are now false. The component exists -- ``isoexec/nn/mla.py``, a fleet component beside
``attention.py`` and ``gdn.py`` -- and there is no Stack tier to fall back to, so a refusal would
have taken GLM off both engines rather than routing it somewhere else.

What made the row servable is one line of the adapter: the kind comes from the mixer's own
``facts()["kind"]`` rather than from which package its class is in. ``Component.facts`` is abstract
precisely so every component states its effective configuration, and the kind is the first thing it
states; a type test would have made "which package is this class in" part of the engine's binding
decision, which it is not.

WHAT IS PROVED HERE, AND WHAT IS NOT

Proved: the row is built, it is the ``mla`` kind, it carries this rank's query-head count with a
replicated second unit, and the two latent widths the engines address the paged cache by. And --
the load-bearing one -- that the component's OWN ``state_specs()`` is byte-for-byte the
``schema/state.py`` fold of the same row, which is what ``_bind``'s ``_check_state_declarations``
compares at install and what both engines size their pages from before any model exists.

Not proved here: the absorbed kernel, the paged latent pool, or a live forward. Those need a GPU
and a real engine, and the row's arithmetic is the component's own -- ``glm4_7_flash_experimental``
compares it bitwise against ``common/mla.py``.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.schema import row_state_specs
from isoexec.models.glm4_7_flash.config import config_from_hf as incumbent_import
from isoexec.models.glm4_7_flash_experimental import Model, import_hf
from isoexec.models.tests.test_glm4_7_flash import HF as TINY_GLM_HF
from isoexec.nn import inventory, place
from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.engine_surface import MLA_KIND, engine_surface
from isoexec.schema import Axis, Placement


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    """The tiny GLM geometry has no sm90 kernel at these widths; the subject is the ROW record."""
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
        yield


def _placed(tp: int = 1):
    """The tiny GLM model, placed for an ENGINE at ``tp``: every core left for ``attach_core``."""
    one = Axis(1, 0, None)
    axis = Axis(tp, 0, object() if tp > 1 else None)
    placement = Placement(
        tp=axis, ep=one, dp=one, pp=one, etp=axis, cp=one, side="engine", leaves=8, leaf_dtype="bf16"
    )
    model = Model(import_hf(TINY_GLM_HF), device="meta")
    place(model, placement)
    return model


def test_a_latent_component_is_an_mla_row_carrying_the_two_cache_widths():
    model = _placed()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    assert surface.rows, "the GLM fixture placed no decoder row"
    mixer = model.lm.layers[0].mixer
    for row in surface.rows:
        assert row.kind == MLA_KIND, row.kind
        assert row.gdn is None and row.latent is not None
        # The latent stream is REPLICATED, so there is no kv head count to shard.
        assert row.local_units == (mixer.heads_local, 0)
        assert row.latent.kv_lora_rank == mixer.kv_lora_rank
        assert row.latent.qk_rope_head_dim == mixer.qk_rope_head_dim
        assert row.scale == pytest.approx(mixer.scale)
        # The engines size ``head_dim`` from the SUM and ``v_head_dim`` from the rank alone, so a
        # record carrying only the sum the cache spec already states could not serve either.
        assert row.latent.kv_lora_rank + row.latent.qk_rope_head_dim > row.latent.kv_lora_rank


def test_the_rows_query_heads_are_the_carrier_configs_heads():
    """``local_units[0]`` is what ``_bind`` hands the paged layer as ``num_heads``.

    Checked against the INCUMBENT ``ModelConfig`` rather than against the mixer the row was built
    from: the engine sized its pages from that config before any model existed, so the row echoing
    its own source would prove nothing about the thing the geometry has to match.
    """
    model = _placed()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    cfg = incumbent_import(TINY_GLM_HF)
    for row in surface.rows:
        record = cfg.layers[row.index][0]
        assert row.local_units == (int(record.num_q_heads), 0)
        assert row.latent.kv_lora_rank == int(record.kv_lora_rank)
        assert row.latent.qk_rope_head_dim == int(record.qk_rope_head_dim)


def test_the_components_cache_declaration_is_the_config_fold_of_the_same_row():
    """What ``_check_state_declarations`` compares at install, compared here without an engine.

    The engine answers ``get_mamba_state_shape_from_config`` / sizes its KV pages from the carrier
    ``ModelConfig`` before any model exists, and the component declares the same cache itself. Two
    declarations of one cache is the drift this refactor removes everywhere else; here the second
    cannot be removed, so it is compared -- and this is that comparison, at the tiny geometry.
    """
    model = _placed()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    cfg = incumbent_import(TINY_GLM_HF)
    for row in surface.rows:
        assert tuple(row.state_specs) == tuple(row_state_specs(cfg.layers[row.index]))


def test_a_mixer_that_declares_no_kind_is_refused_by_name():
    """The adapter reads a declaration; a component that makes none gets a refusal, not a guess."""
    model = _placed()
    model.lm.layers[0].mixer.facts = lambda: {"hidden": 8}
    with pytest.raises(BindingError, match="states no 'kind'"):
        engine_surface(model, inventory=inventory(model), snapshot=None)


def test_an_mla_row_serves_no_gdn_state_and_holds_no_live_tensors():
    """:class:`LatentLive` carries VALUES only: nothing on it is rebound by a weight sync."""
    model = _placed()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    latent = surface.rows[0].latent
    assert not any(isinstance(getattr(latent, f), torch.Tensor) for f in ("kv_lora_rank", "qk_rope_head_dim"))
    assert all(isinstance(getattr(latent, f), int) for f in ("kv_lora_rank", "qk_rope_head_dim"))
