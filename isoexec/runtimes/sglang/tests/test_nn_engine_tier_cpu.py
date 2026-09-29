"""Compare SGLang engine attachment records with trainer and vLLM compositions using
reference-pinned CPU fixtures. Host-specific helpers are exercised with stand-in cores; live
cache, release/resume and numerical checks require engine tests.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest

from isoexec.runtimes.tests._engine_tier import (
    assert_inventory_is_the_vocabulary,
    assert_no_slot_is_waiting,
    assert_only_the_adapter_ops_differ,
    assert_the_arms_run_the_same_ops,
    assert_the_core_settles_the_convolution,
    composition as _composition,
)
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.nn import inventory, resolved_ops
from isoexec.runtimes import parallel as P
from isoexec.runtimes.sglang.bindings import TorchVarlenOverSGLangKV
from isoexec.runtimes.sglang.wrapper import (
    ENGINE_PROVIDER,
    engine_resolution,
    gdn_core_resolution,
)
from isoexec.runtimes.engine_surface import ATTN, GDN_KIND, engine_surface

#: The folder the component tier builds from, spelled once.
FOLDER = "isoexec.models.qwen3_5_35b_a3b"


# This file's subject is the reference composition, and the two trees are placed once for the
# whole file, so the pin has to outlive a function scope.
from isoexec.ops.tests._arch_pin import _reference_composition_module as _reference_composition  # noqa: F401  (autouse here)


@pytest.fixture(scope="module")
def cfg():
    """The incumbent ``ModelConfig`` of the tiny synthetic hybrid MoE checkpoint."""
    return incumbent_import(TINY_MOE_HF)


def _refuse(*_a, **_k):
    """A stand-in for a paged kernel: this file compares COMPOSITIONS and runs no forward."""
    raise AssertionError("this proof compares what was bound, and calls none of it")


def _place(side: str):
    """A whole tiny model, sharded and placed for ``side`` at TP=1, with no checkpoint bytes."""
    model = Model(import_hf(TINY_MOE_HF))
    P.shard_component(model, P.trivial_placement(side=side), device="cpu", weights=None, op_table=ImplementationTable(mode='reference'))
    return model


def _install_sglang_seams(model) -> dict:
    """Everything ``UnifiedModelSGLangWrapper._bind`` installs, with the kernels stood in for.

    The resolutions are built by the wrapper's own helpers, so what this file proves about the
    composition is a fact about the composition the wrapper installs and not about a second one
    assembled to look like it. The loop is the wrapper's loop: it reads ``surface.rows`` and asks no
    row which tier it came from.
    """
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    kinds: dict[str, int] = {}
    for row in surface.rows:
        kinds[row.kind] = kinds.get(row.kind, 0) + 1
        if row.kind == ATTN:
            row.attach_core(
                engine_resolution("attention.core.gqa", TorchVarlenOverSGLangKV.impl_id, _refuse)
            )
        elif row.kind == GDN_KIND:
            row.attach_core(gdn_core_resolution(f"{row.ns}.mixer", _refuse, table=row.block.mixer._op_table))
        else:  # pragma: no cover -- the component tier serves no other kind, and says so by name
            raise AssertionError(row.kind)
    # The head's two stages, through the surface -- the same call ``_bind_head_stages`` makes.
    surface.attach_head_stages(provider=ENGINE_PROVIDER, group=None)
    return kinds


@pytest.fixture(scope="module")
def arms(cfg):
    """``(trainer tree, SGLang engine tree)`` -- both on the component tier, both fully installed."""
    trainer = _place("trainer")
    engine = _place("engine")
    kinds = _install_sglang_seams(engine)
    assert kinds.get(ATTN, 0) > 0 and kinds.get(GDN_KIND, 0) > 0, f"the fixture is not hybrid: {kinds}"
    return trainer, engine




def test_the_model_folder_is_routed_from_the_checkpoint(tmp_path):
    """Route from raw checkpoint architecture and reject a conflicting explicit model folder."""
    import json
    from types import SimpleNamespace

    from isoexec.models import component_folder_for
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
    from isoexec.runtimes.engine_ops import BindingError
    from isoexec.runtimes.sglang.entry import COMPONENT_MODEL_KEY
    from isoexec.runtimes.sglang.wrapper import component_model_folder

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    path = str(tmp_path)
    routed = component_folder_for(TINY_MOE_HF)

    assert component_model_folder(SimpleNamespace(), path) == routed
    assert component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: None}), path) == routed
    assert component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: routed}), path) == routed
    with pytest.raises(BindingError, match="two models in one run"):
        component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: "isoexec.models.mimo_7b"}), path)
    with pytest.raises(BindingError, match=COMPONENT_MODEL_KEY):
        component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: True}), path)


def test_the_deployment_posture_names_no_model_folder(tmp_path):
    """Published kwargs omit the redundant folder choice; explicit user overrides must agree with
    routing.
    """
    import json
    from inspect import signature

    from isoexec.runtimes.sglang import entry

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    cfg = incumbent_import(TINY_MOE_HF)
    posture = entry.json_model_override_args(cfg, str(tmp_path))
    assert entry.COMPONENT_MODEL_KEY not in posture
    kwargs = entry._engine_kwargs_for_model({}, cfg, str(tmp_path))
    assert entry.COMPONENT_MODEL_KEY not in json.loads(kwargs["json_model_override_args"])
    for fn in (entry.json_model_override_args, entry._engine_kwargs_for_model):
        assert "component_model" not in signature(fn).parameters




def test_the_engine_leaves_no_slot_waiting_on_a_verb(arms):
    assert_no_slot_is_waiting(arms[1])


def test_attached_cores_preserve_production_or_explicit_reference_identity(arms):
    """Runtime adapters identify production recipes; explicit reference builds stay reference."""
    _trainer, engine = arms
    attached = {
        f"{site}.{slot}": resolved
        for site, slots in resolved_ops(engine).items()
        for slot, resolved in slots.items()
        if slot in ("core", "lm_head_slice", "log_softmax")
    }
    assert attached, "the fixture attached nothing"
    for site, binding in attached.items():
        if binding.impl.startswith("ref."):
            assert binding.provider == "ops.reference" and binding.version is None, site
        else:
            assert binding.provider == ENGINE_PROVIDER and binding.version is not None, site



def test_the_gdn_core_settles_the_convolution_it_computes(arms):
    # ``gdn_core_resolution`` asks the family facade rather than spelling an id, which is what makes
    # the engine's owned conv the one the trainer resolved.
    assert_the_core_settles_the_convolution(*arms)


def test_ownership_does_not_leak_between_rows(arms):
    """Per-binding ownership wrappers must not mutate shared module-level callables."""
    from isoexec.runtimes.engine_ops import SLICE_IMPL, lm_head_slice_sampled_rows
    from isoexec.runtimes.sglang.wrapper import engine_resolution as resolve_engine

    plain = lm_head_slice_sampled_rows
    owning = resolve_engine("gdn.core", "x", plain, owns={"conv.short": "y"})
    assert owning.owns == {"conv.short": "y"}
    assert not getattr(plain, "owns", None), "owns leaked onto the shared callable"
    bare = resolve_engine("logprobs.lm_head_slice", SLICE_IMPL, plain)
    assert not bare.owns

    _trainer, engine = arms
    cores = [slots["core"] for slots in resolved_ops(engine).values() if "core" in slots]
    gdn_owns = [dict(core.owns) for core in cores if "conv.short" in core.owns]
    attn_owns = [dict(core.owns) for core in cores if "conv.short" not in core.owns]
    assert gdn_owns and attn_owns, (len(gdn_owns), len(attn_owns))
    assert all(o == gdn_owns[0] for o in gdn_owns), gdn_owns
    assert all(o == {} for o in attn_owns), attn_owns




def test_the_two_component_arms_run_the_same_set_of_ops(arms, capsys):
    assert_the_arms_run_the_same_ops(*arms, capsys, host="SGLang")


def test_only_the_engine_owned_ops_are_bound_differently(arms, capsys):
    assert_only_the_adapter_ops_differ(*arms, capsys)


def test_the_engine_inventory_is_the_vocabulary_row_for_row(arms, cfg, capsys):
    assert_inventory_is_the_vocabulary(arms[1], cfg, capsys)


def test_the_weight_sync_receive_path_takes_a_component_tree(arms):
    """Exercise WeightUpdate accounting for component trees in both local-shard and full-tensor
    layouts.
    """
    from isoexec import api
    from isoexec.sync.receiver import WeightUpdate

    _trainer, engine = arms
    rows = api.names(engine)
    assert len(rows) == len(inventory(engine).tensors), "api.names and the inventory disagree on the model"

    for layout in ("local", "full"):
        update = WeightUpdate(engine, version="v-test", layout=layout)
        assert update.required == set(rows)
        assert update.required_source
    # The receive itself, over this model's own shards under the names a sync sends: what is
    # exercised is the accounting -- the logical-name map, the shape and dtype checks, the strict
    # bookkeeping -- not whether copy_ moves bytes.
    update = WeightUpdate(engine, version="v-test", layout="local")
    update.apply([(name, p.detach()) for name, p in engine.named_parameters()])
    assert update.applied_names == set(rows)
    assert not update.failed




def test_the_two_engines_state_one_composition(capsys):
    """Require no composition differences between the two engines' independently attached bindings."""
    from isoexec.runtimes.vllm.bindings import PagedAttentionBinding
    from isoexec.runtimes.vllm.wrapper import ENGINE_PROVIDER as VLLM_PROVIDER
    from isoexec.runtimes.vllm.wrapper import engine_resolution as vllm_engine_resolution
    from isoexec.runtimes.vllm.wrapper import gdn_core_resolution as vllm_gdn_core_resolution

    sgl = _place("engine")
    _install_sglang_seams(sgl)

    vllm = _place("engine")
    surface = engine_surface(vllm, inventory=inventory(vllm), snapshot=None)
    for row in surface.rows:
        if row.kind == ATTN:
            row.attach_core(
                vllm_engine_resolution("attention.core.gqa", PagedAttentionBinding.impl_id, _refuse)
            )
        else:
            row.attach_core(vllm_gdn_core_resolution(f"{row.ns}.mixer", _refuse, table=row.block.mixer._op_table))
    surface.attach_head_stages(provider=VLLM_PROVIDER, group=None)

    left, right = _composition(vllm), _composition(sgl)
    only_vllm, only_sglang = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    differing = sorted(op for op in set(left) & set(right) if left[op] != right[op])
    with capsys.disabled():
        print(
            f"\n  vLLM engine {len(left)} ops vs SGLang engine {len(right)} ops: "
            f"only_vllm={only_vllm} only_sglang={only_sglang} differing={differing}"
        )
    assert not only_vllm and not only_sglang and not differing, (only_vllm, only_sglang, differing)
