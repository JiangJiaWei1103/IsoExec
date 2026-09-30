"""Compare engine-attached component bindings with trainer composition and verify every required
slot is filled. Reference-pinned CPU cases inspect records; production digest admission requires
the real-kernel engine tests.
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
    model_contract_before_engine_placement,
)
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.nn import inventory
from isoexec.runtimes import parallel as P
from isoexec.runtimes.engine_surface import ATTN, GDN_KIND, engine_surface
from isoexec.runtimes.vllm.wrapper import (
    ENGINE_PROVIDER,
    engine_resolution,
    gdn_core_resolution,
)

#: The impl id the engine records for a paged ``attention.core.gqa``, read off the binding that
#: computes it rather than spelled again here.
from isoexec.runtimes.vllm.bindings import PagedAttentionBinding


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


def _install_engine_seams(model) -> dict:
    """Install stand-in cores for the trainer/engine composition comparison below.

    This helper deliberately does not claim to execute the production wrapper. The integration
    test below calls ``UnifiedModelVLLMWrapper._bind`` itself.
    """
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    kinds: dict[str, int] = {}
    for row in surface.rows:
        kinds[row.kind] = kinds.get(row.kind, 0) + 1
        if row.kind == ATTN:
            row.attach_core(
                engine_resolution("attention.core.gqa", PagedAttentionBinding.impl_id, _refuse)
            )
        elif row.kind == GDN_KIND:
            row.attach_core(gdn_core_resolution(f"{row.ns}.mixer", _refuse, table=row.block.mixer._op_table))
        else:  # pragma: no cover -- the component tier serves no other kind, and says so by name
            raise AssertionError(row.kind)
    # The head's two stages, through the surface -- the same call ``_bind_head_stages`` makes, at
    # the TP=1 group this fixture places at.
    surface.attach_head_stages(provider=ENGINE_PROVIDER, group=None)
    return kinds


@pytest.fixture(scope="module")
def arms(cfg):
    """``(trainer tree, engine tree)`` -- both on the component tier, both fully installed."""
    trainer = _place("trainer")
    engine = _place("engine")
    kinds = _install_engine_seams(engine)
    assert kinds.get(ATTN, 0) > 0 and kinds.get(GDN_KIND, 0) > 0, f"the fixture is not hybrid: {kinds}"
    return trainer, engine


@pytest.mark.parametrize("case", ("gqa", "mla", "gdn"))
def test_production_bind_projects_each_state_ref_and_installs_its_bound_op(case, monkeypatch):
    """Exercise the wrapper loop with native attention construction and post-bind checks stood in."""
    import sys
    import types
    from types import SimpleNamespace

    from torch import nn

    from isoexec.runtimes.vllm import wrapper as wrapper_module
    from isoexec.runtimes.vllm.bindings import CprStatePoolBinding

    cfg, model, contract, ref_by_module_id, placement, surface = model_contract_before_engine_placement(case)
    native_layers = []

    class NativeAttention(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            native_layers.append(self)

    class NativeState(nn.Module):
        def core(self, *_args, **_kwargs):
            return None

    for module_name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers"):
        monkeypatch.setitem(sys.modules, module_name, types.ModuleType(module_name))
    attention_module = types.ModuleType("vllm.model_executor.layers.attention")
    attention_module.Attention = NativeAttention
    monkeypatch.setitem(sys.modules, attention_module.__name__, attention_module)

    if case == "mla":
        mla_module = types.ModuleType("isoexec.runtimes.vllm.mla")
        mla_module.make_attention = lambda **kwargs: NativeAttention(**kwargs)
        mla_module.stage = lambda _attention: _refuse
        mla_module.install_kv_wake_reset = lambda: None
        monkeypatch.setitem(sys.modules, mla_module.__name__, mla_module)

    realization_calls = []
    if case == "gdn":
        import isoexec.ops.gdn as gdn_module
        from isoexec.runtimes.vllm import gdn_engine_patch

        monkeypatch.setitem(gdn_module.__dict__, "pin_fla_autotune_configs", lambda: None)
        monkeypatch.setitem(gdn_module.__dict__, "pin_gdn_rmsnorm_rows_per_block", lambda: None)
        monkeypatch.setattr(gdn_engine_patch, "lift_gdn_batch_invariance_veto", lambda: None)
        monkeypatch.setattr(gdn_engine_patch, "install_cpr_lazy_driver", lambda: None)
        monkeypatch.setattr(wrapper_module, "_min_pages", lambda: False)

        def record_realization(**kwargs):
            realization_calls.append(kwargs)
            return NativeState()

        monkeypatch.setattr(wrapper_module, "realize_gdn_state", record_realization)

    projection_name = "project_gdn_state" if case == "gdn" else f"{case}_constructor_kwargs"
    project = getattr(wrapper_module, projection_name)
    projection_calls = []

    def record_projection(model_contract, module_path, **kwargs):
        projection_calls.append((model_contract, module_path, kwargs))
        return project(model_contract, module_path, **kwargs)

    monkeypatch.setattr(wrapper_module, projection_name, record_projection)
    bind = wrapper_module.bind_stateful_op
    binding_calls = []

    def record_binding(target, ref, bound_op, **kwargs):
        binding_calls.append((target, ref, bound_op, kwargs))
        return bind(target, ref, bound_op, **kwargs)

    monkeypatch.setattr(wrapper_module, "bind_stateful_op", record_binding)

    host = wrapper_module.UnifiedModelVLLMWrapper.__new__(wrapper_module.UnifiedModelVLLMWrapper)
    nn.Module.__init__(host)
    cache_config = object()
    host.cfg = cfg
    host.core_model = model
    host.model_contract = contract
    host._state_ref_by_module_id = ref_by_module_id
    host.surface = surface
    host.tp_size = 1
    host.vllm_config = SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(enable_sleep_mode=False),
    )
    host.attention_binding = PagedAttentionBinding()
    host.state_binding = CprStatePoolBinding()
    host.attn_layers = nn.ModuleList()
    host.state_layers = nn.ModuleList()
    host.stage_rows = None
    host.placement = placement
    host._bind_head_stages = lambda: None
    host._attach_checks = lambda: None

    host._bind()

    refs = list(contract.state_refs)
    projection_kwargs = {"tp": 1, **({"conv_layout": "DS"} if case == "gdn" else {})}
    assert projection_calls == [(contract, ref.module_path, projection_kwargs) for ref in refs]
    assert [(target, ref) for target, ref, _bound_op, _kwargs in binding_calls] == [
        (model, ref) for ref in refs
    ]
    assert len(native_layers) == (0 if case == "gdn" else len(refs))
    native_by_prefix = {layer.kwargs["prefix"]: layer for layer in native_layers}
    for ref, (_target, _called_ref, bound_op, kwargs) in zip(refs, binding_calls):
        assert kwargs == {}
        if case == "gdn":
            realized = realization_calls[refs.index(ref)]
            assert realized["projection"] == project(
                contract,
                ref.module_path,
                tp=1,
                conv_layout="DS",
            )
            assert realized["live"].mixer is model.get_submodule(ref.module_path)
            assert realized["prefix"] == f"{ref.module_path}.state"
            assert realized["vllm_config"] is host.vllm_config
            assert realized["min_pages"] is False
            assert host.state_binding.layer(ref.module_path.rsplit(".", 1)[0]) is host.state_layers[refs.index(ref)]
        else:
            native = native_by_prefix[f"{ref.module_path}.core"]
            expected_kwargs = project(contract, ref.module_path, tp=1)
            expected_kwargs.update(cache_config=cache_config, prefix=f"{ref.module_path}.core")
            if case == "gqa":
                expected_kwargs["quant_config"] = None
            assert native.kwargs == expected_kwargs
            assert host.attention_binding.layer(ref.module_path.rsplit(".", 1)[0]) is native
        assert model.get_submodule(ref.module_path).slots.resolved()["core"] is bound_op
        assert bound_op.op == ref.op_id

    expected_gqa = len(refs) if case == "gqa" else 0
    expected_mla = len(refs) if case == "mla" else 0
    expected_gdn = len(refs) if case == "gdn" else 0
    assert host.bound["attention_layers"] == expected_gqa
    assert host.bound["mla_layers"] == expected_mla
    assert host.bound["gdn_layers"] == expected_gdn




def test_the_model_folder_is_routed_from_the_checkpoint(tmp_path):
    """Route from raw checkpoint architecture and reject a conflicting explicit model folder."""
    import json
    from types import SimpleNamespace

    from isoexec.models import component_folder_for
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
    from isoexec.runtimes.engine_ops import BindingError
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY, component_model_folder

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    path = str(tmp_path)
    routed = component_folder_for(TINY_MOE_HF)

    # No key at all, in any of the three shapes an absent one takes: routed, not refused.
    for cfg in (None, {}, {"isoexec": {}}):
        assert component_model_folder(SimpleNamespace(additional_config=cfg), path) == routed

    # A key that agrees is accepted; one that disagrees is two models in one run.
    agreeing = SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: routed}})
    assert component_model_folder(agreeing, path) == routed
    other = SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: "isoexec.models.mimo_7b"}})
    with pytest.raises(BindingError, match="two models in one run"):
        component_model_folder(other, path)
    with pytest.raises(BindingError, match=COMPONENT_MODEL_KEY):
        component_model_folder(SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: True}}), path)


def test_the_trainer_and_this_engine_route_a_checkpoint_to_one_folder(tmp_path):
    """The invariant the routing exists for, asserted across the tier boundary."""
    import json
    from types import SimpleNamespace

    from isoexec.integrations.skyrl import model_folder as trainer_door
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
    from isoexec.runtimes.vllm.registration import component_model_folder

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    path = str(tmp_path)
    assert component_model_folder(SimpleNamespace(additional_config=None), path) == trainer_door.resolve(path)




def test_the_engine_leaves_no_slot_waiting_on_a_verb(arms):
    assert_no_slot_is_waiting(arms[1])


def test_the_gdn_core_settles_the_convolution_it_computes(arms):
    assert_the_core_settles_the_convolution(*arms)




def test_the_two_component_arms_run_the_same_set_of_ops(arms, capsys):
    assert_the_arms_run_the_same_ops(*arms, capsys, host="vLLM")


def test_only_the_engine_owned_ops_are_bound_differently(arms, capsys):
    assert_only_the_adapter_ops_differ(*arms, capsys)


def test_the_engine_inventory_is_the_vocabulary_row_for_row(arms, cfg, capsys):
    assert_inventory_is_the_vocabulary(arms[1], cfg, capsys)


@pytest.mark.parametrize("targets", [None, [1, 3]])
def test_explicit_reference_head_executes_its_selected_family(targets, monkeypatch):
    import torch
    import isoexec.runtimes.engine_surface as surface_module
    from isoexec.checks.execution import Record, execution_view
    from isoexec.core.registry_build import build_registry
    from isoexec.ops.logprobs.temperature import temperature_divide

    def production_call(*args, **kwargs):
        raise AssertionError("an explicit reference head must not execute a production normalizer")

    monkeypatch.setattr(surface_module, "log_softmax_rowinv_full", production_call)
    model = _place("engine")
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    surface.attach_head_stages(provider=ENGINE_PROVIDER, group=None)
    binding = model.lm.head.slots.resolved()["log_softmax"]
    assert binding.impl == "ref.log_softmax"
    assert binding.provider == "ops.reference" and binding.version is None

    logits = torch.tensor([[0.0, 2.0, -1.0, 0.25], [-0.5, 1.5, 3.0, -2.0]])
    targets = None if targets is None else torch.tensor(targets)
    temperature = 0.7
    actual = model.lm.head.slots.log_softmax(logits, targets, temperature)
    expected = torch.log_softmax(temperature_divide(logits, temperature), dim=-1)
    if targets is not None:
        expected = expected.gather(-1, targets[:, None]).squeeze(-1)
    assert torch.equal(actual, expected)

    record = Record("lm.head", binding.op, binding.impl, binding.version, binding.provider, binding.inputs)
    identity = execution_view([record], build_registry())[binding.op]["lm.head"]
    assert identity["twin_class"] == "logprobs.log_softmax:ref.log_softmax"
    assert identity["version"] is None
