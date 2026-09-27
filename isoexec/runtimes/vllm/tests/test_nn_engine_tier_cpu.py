"""PROOF (L0, CPU): a trainer and an engine on the COMPONENT tier fold to the same composition.

The port this file guards is the engine half of the model-tier move. Its acceptance test is not
"the engine builds" -- it is that a trainer on ``isoexec.nn`` and an engine on ``isoexec.nn`` state
the SAME execution digest, and state it for the right reason: the same op ids, the same impl ids (or
impls the registry declares proven-equal), and the same declared inputs. So this file compares the
two compositions entry for entry and prints the three-way diff the trainer port prints.

WHAT THE ENGINE FILLS, AND THAT IT FILLS EVERYTHING

``isoexec.nn`` leaves exactly three slots to an engine adapter: the two mixers' cache-bearing
``core`` (plus the GDN row's ``conv``, which the attached core settles by saying whether it computes
the convolution itself) and the head's row selection and vocab-parallel normalizer. This file
installs precisely what ``UnifiedModelVLLMWrapper._bind`` installs -- the same resolutions, from the
same helpers -- with stand-in callables in place of the paged kernels, and then asserts that
``verify_placed`` reports no slot still waiting on a verb anybody owes. A slot left waiting is what
``records_from_tree`` refuses before any digest exists, so this is the same statement the digest
makes, taken one step earlier where the refusal names the site.

The arch is pinned to the reference for the reason every other nn parity file pins it: the tiny
geometry has no sm90 kernel at width 32, so on this 8xH100 node an unpinned run would compare
kernels against plain torch and fail for a reason that is not the subject. The SHIPPED-geometry,
real-kernel arm of this comparison needs a 67 GiB checkpoint and a live vLLM engine and is run
separately.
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


# This file's subject is the REFERENCE composition, and the two trees are placed once for the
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
    """Everything ``UnifiedModelVLLMWrapper._bind`` installs, with the kernels stood in for.

    The resolutions are built by the wrapper's OWN helpers, so what this file proves about the
    composition is a fact about the composition the wrapper installs and not about a second one
    assembled to look like it.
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


# ---- how a deployment asks for the tier -----------------------------------------------------------


def test_the_model_folder_is_routed_from_the_checkpoint(tmp_path):
    """Which model a checkpoint IS is not a deployment choice.

    It is the same architecture fact ``models.config_for`` has always read off ``config.json``, so
    this engine routes it (``models.component_folder_for``) instead of requiring a deployment to
    restate it -- and the trainer's half routes the same checkpoint through the same function, so
    the two sides cannot name two models. A folder that could be stated independently of the
    checkpoint is a folder that could be stated WRONGLY, and the symptom is an execution-digest
    mismatch hours into a run.

    An explicitly named key is still read, for deployments that set one: it has to AGREE.
    """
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


# ---- what the engine owes, and that it supplied all of it -----------------------------------------


def test_the_engine_leaves_no_slot_waiting_on_a_verb(arms):
    assert_no_slot_is_waiting(arms[1])


def test_the_gdn_core_settles_the_convolution_it_computes(arms):
    assert_the_core_settles_the_convolution(*arms)


# ---- the acceptance test -------------------------------------------------------------------------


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
