"""Check MLA row adaptation from declared kind, local query heads and replicated latent cache
geometry. Component state declarations must match the config fold; live kernel and cache
behavior is tested separately.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest
import torch

from isoexec.schema import row_state_specs
from isoexec.models.glm4_7_flash.config import config_from_hf as incumbent_import
from isoexec.models.glm4_7_flash import Model
from isoexec.models.glm4_7_flash.component_config import import_hf
from isoexec.models.tests.test_glm4_7_flash_cpu import HF as TINY_GLM_HF
from isoexec.nn import inventory, place
from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.engine_surface import MLA_KIND, engine_surface
from isoexec.schema import Axis, Placement


# The tiny GLM geometry has no sm90 kernel at these widths; the subject is the row record.
from isoexec.ops.tests._arch_pin import _reference_composition_module as _reference_composition  # noqa: F401  (autouse here)


def _placed(tp: int = 1):
    """The tiny GLM model, placed for an engine at ``tp``: every core left for ``attach_core``."""
    one = Axis(1, 0, None)
    axis = Axis(tp, 0, object() if tp > 1 else None)
    placement = Placement(
        tp=axis, ep=one, dp=one, pp=one, etp=axis, cp=one, side="engine", leaves=8, leaf_dtype="bf16"
    )
    model = Model(import_hf(TINY_GLM_HF), device="meta")
    place(model, placement, op_table=ImplementationTable(mode='reference'))
    return model


def test_a_latent_component_is_an_mla_row_carrying_the_two_cache_widths():
    model = _placed()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    assert surface.rows, "the GLM fixture placed no decoder row"
    mixer = model.lm.layers[0].mixer
    for row in surface.rows:
        assert row.kind == MLA_KIND, row.kind
        assert row.gdn is None and row.latent is not None
        # The latent stream is replicated, so there is no kv head count to shard.
        assert row.local_units == (mixer.heads_local, 0)
        assert row.latent.kv_lora_rank == mixer.kv_lora_rank
        assert row.latent.qk_rope_head_dim == mixer.qk_rope_head_dim
        assert row.scale == pytest.approx(mixer.scale)
        # The engines size ``head_dim`` from the sum and ``v_head_dim`` from the rank alone, so a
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
    """Compare component cache declarations with the independent config fold used before engine
    model construction.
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
    """:class:`LatentLive` carries values only: nothing on it is rebound by a weight sync."""
    model = _placed()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    latent = surface.rows[0].latent
    assert not any(isinstance(getattr(latent, f), torch.Tensor) for f in ("kv_lora_rank", "qk_rope_head_dim"))
    assert all(isinstance(getattr(latent, f), int) for f in ("kv_lora_rank", "qk_rope_head_dim"))
