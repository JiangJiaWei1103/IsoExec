"""PROOF (L0, CPU): the SGLang engine on the COMPONENT tier folds to the trainer's composition.

This is the SGLang half of the model-tier move, and its acceptance test is the same one the vLLM
half was held to (``runtimes/vllm/tests/test_nn_engine_tier_cpu.py``): a trainer on ``isoexec.nn``
and an SGLang engine on ``isoexec.nn`` must state the same composition, and state it
for the right reason -- the same op ids, the same impl ids, the same declared inputs -- with the
three-way diff printed rather than asserted away.

WHY THIS FILE EXISTS BESIDE THE VLLM ONE RATHER THAN BEING PARAMETRIZED OVER BOTH

Because what it proves is that THIS host's ``_bind`` installs that composition, and the two hosts
bind through different objects: SGLang's core goes through ``RadixAttention`` into a registered
attention backend, vLLM's through its own paged layer, and the two state layers key on different
slot-id sources. A shared fixture would have to pick one host's helpers, and then the other host's
port would be proven by a file that never calls it. So the helpers below are
``runtimes/sglang/wrapper``'s own -- the same functions ``UnifiedModelSGLangWrapper._bind`` calls,
with stand-in callables in place of the paged kernels -- and the LAST test subtracts this host's
composition from the vLLM host's, which is the statement that the two engines agree and the one
thing a single file could not have said.

SGLANG ITSELF IS NOT IMPORTED HERE, and cannot be: ``sglang`` is absent from every venv on this
node. That is exactly why this proof is written at the composition level. Everything it compares --
which ops each side resolved, which impl each named, which inputs each recorded, what the head's two
engine stages were filled with, what each core owns -- is decided by ``_bind``'s arguments and not by
the engine behind them, so the port is provable here in full. What is NOT provable here is the live
half: bitwise logprobs, the KV write seam, release/resume and the cpr pools. Those need a live
SGLang worker.

The arch is pinned to the reference for the reason every other nn parity file pins it: the tiny
geometry has no sm90 kernel at width 32, so on this node an unpinned run would compare kernels
against plain torch and fail for a reason that is not the subject.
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


def _install_sglang_seams(model) -> dict:
    """Everything ``UnifiedModelSGLangWrapper._bind`` installs, with the kernels stood in for.

    The resolutions are built by the wrapper's OWN helpers, so what this file proves about the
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


# ---- how a deployment asks for the tier -----------------------------------------------------------


def test_the_model_folder_is_routed_from_the_checkpoint(tmp_path):
    """Which model a checkpoint IS is not a deployment choice; see the vLLM twin of this case.

    SGLang's key still arrives the way ``isoexec_model_path`` and ``isoexec_run_config`` do -- the
    loader ``setattr``s every json-model-override key onto the ``hf_config`` verbatim -- and it is
    still read. It just no longer CHOOSES: it has to agree with what the checkpoint routes to.
    """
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
    """``entry.json_model_override_args`` never writes the folder key, and takes no argument for it.

    It used to: the folder was a deployment declaration and this was SGLang's door for it. The
    wrapper now routes the folder from the checkpoint it is pointed at, so a posture that restated
    it would be a second place for one answer to be wrong. The key is still READ where a deployment
    set it by hand (``wrapper.component_model_folder``), and refused when it disagrees.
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


# ---- what the engine owes, and that it supplied all of it -----------------------------------------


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
    """One row's ``owns`` is that row's, although every head binds the same module-level callable.

    ``engine_resolution`` stamps ``owns`` on a ``functools.wraps`` shim rather than on the callable
    handed in, for exactly this reason. Stamping the callable would have the second row's ownership
    statement read back at the first, and the head's ``lm_head_slice`` -- one module-level function
    bound at every head -- is where that would have shown first.
    """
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


# ---- the acceptance test -------------------------------------------------------------------------


def test_the_two_component_arms_run_the_same_set_of_ops(arms, capsys):
    assert_the_arms_run_the_same_ops(*arms, capsys, host="SGLang")


def test_only_the_engine_owned_ops_are_bound_differently(arms, capsys):
    assert_only_the_adapter_ops_differ(*arms, capsys)


def test_the_engine_inventory_is_the_vocabulary_row_for_row(arms, cfg, capsys):
    assert_inventory_is_the_vocabulary(arms[1], cfg, capsys)


def test_the_weight_sync_receive_path_takes_a_component_tree(arms):
    """SGLang's loader is ``sync.receiver.WeightUpdate``, and it must read this tier's model.

    This is the one part of the port that is NOT ``_bind``'s and is not shared with the vLLM host:
    vLLM's ``load_weights`` calls ``api.load`` directly, while SGLang's ``weights.direct_loader``
    drives a bounded ``WeightUpdate`` whose accounting is built from ``api.names(model)``,
    ``model.shard_plan`` and ``model.named_buffers()``. Each of those reads a fact an
    ``isoexec.nn`` tree answers through a different door from a ``Stack``, so "the tier is bound"
    would not by itself say the engine can be resynced -- and being resyncable is the whole point of
    an RL rollout engine.

    Both layouts, because they take different paths through the accounting: ``local`` requires this
    rank's shards and ``full`` additionally folds the shard plan under the checkpoint's ties.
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
    # The receive itself, over this model's OWN shards under the names a sync sends: what is
    # exercised is the accounting -- the logical-name map, the shape and dtype checks, the strict
    # bookkeeping -- not whether copy_ moves bytes.
    update = WeightUpdate(engine, version="v-test", layout="local")
    update.apply([(name, p.detach()) for name, p in engine.named_parameters()])
    assert update.applied_names == set(rows)
    assert not update.failed


# ---- the two engines, subtracted -------------------------------------------------------------------


def test_the_two_engines_state_one_composition(capsys):
    """SGLang's component engine and vLLM's component engine bind the SAME composition.

    The fleet flip this port exists for is one change across two engines, and this is the line that
    says the two halves landed on the same place. They differ in the CACHE their attention cores read
    -- SGLang's ``RadixAttention`` over a token pool, vLLM's paged layer -- and in nothing a peer
    comparison reads: both bindings name ``torch_varlen_fa3_ns1_paged``, because the kernel over the
    pages is the same pinned trainer kernel on both, and every other op is resolved through the same
    family facade on both.

    Asserted as an EMPTY difference rather than as an allowed one, deliberately: if the two engines
    ever do need to name different impls at a site, that is a change to what an engine is, and it
    should arrive as this test failing rather than as a widened expectation.
    """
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
