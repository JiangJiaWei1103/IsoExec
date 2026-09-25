"""PROOF (L0, CPU): the SGLang engine on the COMPONENT tier folds to the trainer's composition.

This is the SGLang half of the model-tier move, and its acceptance test is the same one the vLLM
half was held to (``runtimes/vllm/tests/test_nn_engine_tier_cpu.py``, whose prose explains at length
why the comparison is against the component TRAINER and not against the Stack engine): a trainer on
``isoexec.nn`` and an SGLang engine on ``isoexec.nn`` must state the same composition, and state it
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

import pytest

from isoexec.checks.execution import PLACEMENT_SCOPED, records_from_tree
from isoexec.common.vocabulary import sub_tensor_table
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.nn import inventory, resolved_ops, verify_placed
from isoexec.runtimes import parallel as P
from isoexec.runtimes.sglang.bindings import TorchVarlenOverSGLangKV
from isoexec.runtimes.sglang.wrapper import (
    ENGINE_PROVIDER,
    engine_resolution,
    gdn_core_resolution,
)
from isoexec.runtimes.engine_surface import ATTN, GDN_KIND, component_surface
from isoexec.runtimes.vllm.wrapper import (
    SLICE_IMPL,
    lm_head_slice_sampled_rows,
    log_softmax_rowinv_full,
)

#: The folder the component tier builds from, spelled once.
FOLDER = "isoexec.models.qwen3_5_35b_experimental"


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    """Pin the non-accelerator arch: this file's subject is the REFERENCE composition.

    MODULE scoped, because the two trees are placed once for the whole file and ``nn.place`` reads
    the arch while they are placed.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
        yield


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
    P.shard_component(model, P.trivial_placement(side=side), device="cpu", weights=None)
    return model


def _install_sglang_seams(model) -> dict:
    """Everything ``UnifiedModelSGLangWrapper._bind`` installs, with the kernels stood in for.

    The resolutions are built by the wrapper's OWN helpers, so what this file proves about the
    composition is a fact about the composition the wrapper installs and not about a second one
    assembled to look like it. The loop is the wrapper's loop: it reads ``surface.rows`` and asks no
    row which tier it came from.
    """
    surface = component_surface(model, inventory=inventory(model), snapshot=None)
    kinds: dict[str, int] = {}
    for row in surface.rows:
        kinds[row.kind] = kinds.get(row.kind, 0) + 1
        if row.kind == ATTN:
            row.attach_core(
                engine_resolution("attention.core.gqa", TorchVarlenOverSGLangKV.impl_id, _refuse)
            )
        elif row.kind == GDN_KIND:
            row.attach_core(gdn_core_resolution(f"{row.ns}.mixer", _refuse))
        else:  # pragma: no cover -- the component tier serves no other kind, and says so by name
            raise AssertionError(row.kind)
    from isoexec.nn import resolve as resolve_op

    family = resolve_op("logprobs.log_softmax", site="lm.head.log_softmax")
    surface.attach_head_stages(
        lambda: engine_resolution("logprobs.lm_head_slice", SLICE_IMPL, lm_head_slice_sampled_rows),
        lambda: engine_resolution(family.op, family.impl, log_softmax_rowinv_full),
    )
    return kinds


@pytest.fixture(scope="module")
def arms(cfg):
    """``(trainer tree, SGLang engine tree)`` -- both on the component tier, both fully installed."""
    trainer = _place("trainer")
    engine = _place("engine")
    kinds = _install_sglang_seams(engine)
    assert kinds.get(ATTN, 0) > 0 and kinds.get(GDN_KIND, 0) > 0, f"the fixture is not hybrid: {kinds}"
    return trainer, engine


def _composition(model) -> dict[str, tuple[str, tuple]]:
    """``{op id: (impl id, the inputs the fold would digest)}`` for a placed component tree.

    The digest's own fold is not taken here for the reason the vLLM twin gives in full: a REFERENCE
    composition names impl ids no ``spec.py`` declares, deliberately, so a reference can never
    compare equal to the kernel it is a reference for. What is compared instead is everything the
    fold reads BEFORE the registry.
    """
    out: dict[str, tuple[str, tuple]] = {}
    for record in records_from_tree(model):
        # The placement's own byte movement is out of the shared digest on BOTH sides
        # (``checks/execution.PLACEMENT_SCOPED``), which is what lets a TP=1 trainer compare equal
        # to a TP=8 engine.
        if record.op in PLACEMENT_SCOPED:
            continue
        inputs = () if record.inputs is None else tuple(sorted(record.inputs.items(), key=lambda kv: kv[0]))
        if record.op in out and out[record.op] != (record.impl, inputs):
            raise AssertionError(f"{record.op} folds two ways in one model: {out[record.op]} vs {record.impl}")
        out[record.op] = (record.impl, inputs)
    return out


#: The ops an ENGINE binds and a trainer resolves for itself -- the closed set of this tier's
#: injection points, and the ops their callables own. Identical to the vLLM host's list, because it
#: is a property of ``isoexec.nn`` and not of either engine.
ENGINE_BOUND_OPS = frozenset(
    {"attention.core.gqa", "gdn.core", "gdn.l2norm", "gdn.gating", "conv.short", "logprobs.lm_head_slice"}
)

#: The engine-bound ops whose impl id a trainer would not have named, and the whole of that list.
DIFFERING_OPS = frozenset({"attention.core.gqa", "logprobs.lm_head_slice"})


# ---- how a deployment asks for the tier -----------------------------------------------------------


def test_the_tier_is_a_deployment_declaration_and_defaults_to_the_stack():
    """No key on the config, no component tier. Nothing here resolves one from the checkpoint.

    SGLang hands a model class only ``config`` and ``quant_config``, so the declaration travels as a
    json-model-override key exactly as ``isoexec_model_path`` and ``isoexec_run_config`` already do.
    Absent is the incumbent, which is what every deployment says today.
    """
    from types import SimpleNamespace

    from isoexec.runtimes.sglang.bindings import BindingError
    from isoexec.runtimes.sglang.entry import COMPONENT_MODEL_KEY
    from isoexec.runtimes.sglang.wrapper import component_model_folder

    assert component_model_folder(SimpleNamespace()) is None
    assert component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: None})) is None
    assert component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: FOLDER})) == FOLDER
    with pytest.raises(BindingError, match=COMPONENT_MODEL_KEY):
        component_model_folder(SimpleNamespace(**{COMPONENT_MODEL_KEY: True}))


def test_the_deployment_posture_carries_the_folder_only_when_one_is_named(tmp_path):
    """``entry.json_model_override_args`` is the door, and it stays shut unless a caller opens it."""
    import json

    from isoexec.runtimes.sglang import entry

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    cfg = incumbent_import(TINY_MOE_HF)
    default = entry.json_model_override_args(cfg, str(tmp_path))
    assert entry.COMPONENT_MODEL_KEY not in default
    named = entry.json_model_override_args(cfg, str(tmp_path), component_model=FOLDER)
    assert named[entry.COMPONENT_MODEL_KEY] == FOLDER
    kwargs = entry._engine_kwargs_for_model({}, cfg, str(tmp_path), component_model=FOLDER)
    assert json.loads(kwargs["json_model_override_args"])[entry.COMPONENT_MODEL_KEY] == FOLDER


def test_a_latent_attention_checkpoint_is_refused_by_name_on_the_component_tier():
    """``isoexec.nn`` ships no MLA component, so a checkpoint with MLA rows has no component tier.

    Refused at install, naming THIS host's key -- a reader has to change the json-model-override
    argument, not vLLM's ``additional_config`` -- and naming the missing ROW KIND rather than a flag
    that is off. The Stack tier serves MLA on this host and keeps serving it.
    """
    from isoexec.runtimes.sglang.entry import COMPONENT_MODEL_KEY
    from isoexec.runtimes.sglang.wrapper import component_tier_refusals

    hybrid = incumbent_import(TINY_MOE_HF)
    assert component_tier_refusals(hybrid, folder=FOLDER) == []
    mla = _tiny_mla_config()
    refusals = component_tier_refusals(mla, folder=FOLDER)
    assert len(refusals) == 1
    assert COMPONENT_MODEL_KEY in refusals[0] and "latent-attention" in refusals[0]


def _tiny_mla_config():
    """The tiny hybrid config with its first mixer replaced by a latent-attention record."""
    import dataclasses

    from isoexec.schema import MLA

    cfg = incumbent_import(TINY_MOE_HF)
    _mixer, mlp = cfg.layers[0]
    latent = MLA(
        num_q_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        rope_theta=10000.0,
    )
    return dataclasses.replace(cfg, layers=((latent, mlp), *cfg.layers[1:]))


# ---- what the engine owes, and that it supplied all of it -----------------------------------------


def test_the_engine_leaves_no_slot_waiting_on_a_verb(arms):
    """``attach_core`` and the two head stages are the whole of the engine's side of the contract."""
    _trainer, engine = arms
    owed = {
        site: {slot: verb for slot, verb in slots.items() if not verb.startswith("nothing does:")}
        for site, slots in verify_placed(engine).items()
    }
    still_owed = {site: slots for site, slots in owed.items() if slots}
    assert not still_owed, still_owed


def test_every_core_this_host_attaches_names_this_host(arms):
    """The provider is report material, and a record stamped ``runtimes.vllm`` here would be false.

    ``nn/attention.py::attach_core`` promises the engine's kernel "shows up in the identity report as
    the vLLM or SGLang binding it is". Nothing hashes the provider, so this is the only place that
    sentence can be held to. What the fold DOES refuse is ``provider="test"`` -- a slot filled with a
    bare callable -- so a real provider is also what keeps that refusal meaningful.
    """
    _trainer, engine = arms
    attached = {
        f"{site}.{slot}": resolved.provider
        for site, slots in resolved_ops(engine).items()
        for slot, resolved in slots.items()
        if slot in ("core", "lm_head_slice", "log_softmax")
    }
    assert attached, "the fixture attached nothing"
    wrong = {k: v for k, v in attached.items() if v != ENGINE_PROVIDER}
    assert not wrong, wrong


def test_the_gdn_core_settles_the_convolution_it_computes(arms):
    """The attached core says it reads the paged conv window, so the row runs no standalone conv.

    And it must name the convolution the TRAINER resolved -- which is why ``gdn_core_resolution``
    asks the family facade instead of spelling an id. The vLLM port measured what spelling one costs:
    three per-op differences out of twenty-one, at sites running the identical kernel.
    """
    trainer, engine = arms
    trainer_conv = {slots["conv"].impl for slots in resolved_ops(trainer).values() if "conv" in slots}
    assert trainer_conv, "the trainer fixture resolved no standalone convolution"
    engine_conv = set()
    for site, slots in resolved_ops(engine).items():
        core = slots.get("core")
        if core is None or "conv.short" not in core.owns:
            continue
        engine_conv.add(core.owns["conv.short"])
        assert "conv" not in slots, f"{site}: the core owns conv.short and a standalone conv is also bound"
    assert engine_conv == trainer_conv, f"engine {sorted(engine_conv)} vs trainer {sorted(trainer_conv)}"


def test_ownership_does_not_leak_between_rows(arms):
    """One row's ``owns`` is that row's, although every head binds the same module-level callable.

    ``engine_resolution`` stamps ``owns`` on a ``functools.wraps`` shim rather than on the callable
    handed in, for exactly this reason. Stamping the callable would have the second row's ownership
    statement read back at the first, and the head's ``lm_head_slice`` -- one module-level function
    bound at every head -- is where that would have shown first.
    """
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
    """The op-id sets, subtracted both ways. This is the half of the acceptance test a CPU can take."""
    trainer, engine = arms
    left, right = _composition(trainer), _composition(engine)
    only_trainer, only_engine = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    with capsys.disabled():
        print(
            f"\n  component trainer {len(left)} ops vs component SGLANG engine {len(right)} ops: "
            f"only_trainer={only_trainer} only_engine={only_engine}"
        )
    assert not only_trainer and not only_engine, (only_trainer, only_engine)


def test_only_the_engine_owned_ops_are_bound_differently(arms, capsys):
    """Every op the two arms name a different impl for is one this tier hands to an engine adapter.

    The complement is what this really asserts: for every OTHER op the two arms resolved the same
    impl with the same inputs, because they asked the same family facade the same question.
    """
    trainer, engine = arms
    left, right = _composition(trainer), _composition(engine)
    differing = sorted(op for op in set(left) & set(right) if left[op] != right[op])
    identical = sorted(op for op in set(left) & set(right) if left[op] == right[op])
    with capsys.disabled():
        print(f"  differing per op ({len(differing)}): {differing}")
        print(f"  identical per op ({len(identical)}): {identical}")
    assert differing == sorted(DIFFERING_OPS), (
        {op: (left[op], right[op]) for op in differing},
        "the set of ops an engine binds differently is closed: every member is a slot isoexec.nn "
        "leaves to an adapter, or an op such a slot's callable owns",
    )
    assert identical, "the two arms agreed on nothing, so this comparison proves nothing"
    assert ENGINE_BOUND_OPS - DIFFERING_OPS <= set(identical), sorted(
        (ENGINE_BOUND_OPS - DIFFERING_OPS) - set(identical)
    )


def test_the_engine_inventory_is_the_vocabulary_row_for_row(arms, cfg, capsys):
    """``nn.inventory`` replaces ``sub_tensor_table``, and the weight sync reads it."""
    _trainer, engine = arms
    got, reference = dict(inventory(engine).tensors), sub_tensor_table(cfg)
    assert set(got) == set(reference), (
        f"only inventory {sorted(set(got) - set(reference))[:4]}, "
        f"only vocabulary {sorted(set(reference) - set(got))[:4]}"
    )
    differing = [n for n in reference if got[n] != reference[n]]
    with capsys.disabled():
        print(f"  engine inventory rows {len(got)} == sub_tensor_table rows {len(reference)}, "
              f"{len(differing)} differing")
    assert not differing, differing[:5]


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
    from isoexec.runtimes.vllm.wrapper import engine_resolution as vllm_engine_resolution
    from isoexec.runtimes.vllm.wrapper import gdn_core_resolution as vllm_gdn_core_resolution

    sgl = _place("engine")
    _install_sglang_seams(sgl)

    vllm = _place("engine")
    surface = component_surface(vllm, inventory=inventory(vllm), snapshot=None)
    for row in surface.rows:
        if row.kind == ATTN:
            row.attach_core(
                vllm_engine_resolution("attention.core.gqa", PagedAttentionBinding.impl_id, _refuse)
            )
        else:
            row.attach_core(vllm_gdn_core_resolution(f"{row.ns}.mixer", _refuse))
    from isoexec.nn import resolve as resolve_op

    family = resolve_op("logprobs.log_softmax", site="lm.head.log_softmax")
    surface.attach_head_stages(
        lambda: vllm_engine_resolution("logprobs.lm_head_slice", SLICE_IMPL, lm_head_slice_sampled_rows),
        lambda: vllm_engine_resolution(family.op, family.impl, log_softmax_rowinv_full),
    )

    left, right = _composition(vllm), _composition(sgl)
    only_vllm, only_sglang = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    differing = sorted(op for op in set(left) & set(right) if left[op] != right[op])
    with capsys.disabled():
        print(
            f"\n  vLLM engine {len(left)} ops vs SGLang engine {len(right)} ops: "
            f"only_vllm={only_vllm} only_sglang={only_sglang} differing={differing}"
        )
    assert not only_vllm and not only_sglang and not differing, (only_vllm, only_sglang, differing)


# ---- why the tiers do not agree, as a number -----------------------------------------------------


def test_the_stack_engine_table_carries_ops_this_model_never_resolves(arms, cfg, capsys):
    """The measured cause of the tier gap on THIS host: a whole-host table states ops no site has.

    Not a defect of either tier: a table describes what the HOST can serve and a tree describes what
    the MODEL resolved. It is why a component trainer and a Stack SGLang engine cannot hand-shake,
    and therefore why flipping one side of the fleet without the other would fail loudly.
    """
    from isoexec.ops.reference import reference_table
    from isoexec.runtimes.sglang.wrapper import engine_op_table

    _trainer, engine = arms
    table = engine_op_table(cfg, reference_table())
    left = {
        op
        for op_id in table.op_ids()
        for op in (op_id, *table[op_id].owns)
        if op not in PLACEMENT_SCOPED
    }
    right = set(_composition(engine))
    only_stack, only_component = sorted(left - right), sorted(right - left)
    with capsys.disabled():
        print(
            f"  Stack SGLang table {len(left)} ops vs component SGLang engine {len(right)} ops: "
            f"only_stack={only_stack} only_component={only_component}"
        )
    assert only_stack, "the table carried no op this model leaves unresolved; the tier gap is elsewhere"
    assert not only_component, only_component
