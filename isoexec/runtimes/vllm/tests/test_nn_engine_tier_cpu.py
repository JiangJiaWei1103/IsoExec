"""PROOF (L0, CPU): a trainer and an engine on the COMPONENT tier fold to the same composition.

The port this file guards is the engine half of the model-tier move. Its acceptance test is not
"the engine builds" -- it is that a trainer on ``isoexec.nn`` and an engine on ``isoexec.nn`` state
the SAME execution digest, and state it for the right reason: the same op ids, the same impl ids (or
impls the registry declares proven-equal), and the same declared inputs. So this file compares the
two compositions entry for entry and prints the three-way diff the trainer port prints.

WHY THE COMPARISON IS AGAINST THE COMPONENT TRAINER AND NOT AGAINST THE STACK ENGINE

Because the two tiers are known NOT to agree, and the reason is the whole motivation for this port.
An ``OpTable`` is a WHOLE-HOST table: it carries an entry for every op the host can serve, whether
or not this model resolves one. Qwen3.5-35B-A3B has no dense MLP row and runs at TP=1 in this
comparison, so ``mlp.act`` and ``collectives.tree_all_reduce`` are in the table and at no site of
the model. A tree records what it RESOLVED, so those two entries are simply absent from it. The
last test below states that difference as a number, so that "the two tiers disagree" stays a
measured fact with a named cause rather than a thing everybody remembers.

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

import pytest

from isoexec.checks.execution import PLACEMENT_SCOPED, records_from_tree
from isoexec.common.vocabulary import sub_tensor_table
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.nn import inventory, resolved_ops, verify_placed
from isoexec.runtimes import parallel as P
from isoexec.runtimes.engine_surface import ATTN, GDN_KIND, component_surface
from isoexec.runtimes.vllm.wrapper import (
    SLICE_IMPL,
    engine_resolution,
    gdn_core_resolution,
    lm_head_slice_sampled_rows,
    log_softmax_rowinv_full,
)

#: The impl id the engine records for a paged ``attention.core.gqa``, read off the binding that
#: computes it rather than spelled again here.
from isoexec.runtimes.vllm.bindings import PagedAttentionBinding


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    """Pin the non-accelerator arch: this file's subject is the REFERENCE composition.

    MODULE scoped, because the two trees are placed once for the whole file and ``nn.place`` reads
    the arch while they are placed. A function-scoped pin would be undone before the module-scoped
    fixture that needs it ever ran, which is not a pin.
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


def _install_engine_seams(model) -> dict:
    """Everything ``UnifiedModelVLLMWrapper._bind`` installs, with the kernels stood in for.

    The resolutions are built by the wrapper's OWN helpers, so what this file proves about the
    composition is a fact about the composition the wrapper installs and not about a second one
    assembled to look like it.
    """
    surface = component_surface(model, inventory=inventory(model), snapshot=None)
    kinds: dict[str, int] = {}
    for row in surface.rows:
        kinds[row.kind] = kinds.get(row.kind, 0) + 1
        if row.kind == ATTN:
            row.attach_core(
                engine_resolution("attention.core.gqa", PagedAttentionBinding.impl_id, _refuse)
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
    """``(trainer tree, engine tree)`` -- both on the component tier, both fully installed."""
    trainer = _place("trainer")
    engine = _place("engine")
    kinds = _install_engine_seams(engine)
    assert kinds.get(ATTN, 0) > 0 and kinds.get(GDN_KIND, 0) > 0, f"the fixture is not hybrid: {kinds}"
    return trainer, engine


def _composition(model) -> dict[str, tuple[str, tuple]]:
    """``{op id: (impl id, the inputs the fold would digest)}`` for a placed component tree.

    The digest's OWN fold is not taken here, and that is deliberate rather than a shortcut. Folding
    needs the registry to answer for every ``(op, impl)`` pair, and a REFERENCE composition has no
    answer by design: ``ops/reference.py`` states each op in plain torch under an id no ``spec.py``
    declares, precisely so a reference can never compare equal to the kernel it is a reference for.
    That admission is keyed on the reference PROVIDER, and an owned record inherits the provider of
    the callable that owns it -- so the engine's fused GDN core, whose provider is this host, names
    a reference convolution and the fold refuses the pair. On an accelerator every impl here is
    declared and the fold runs; that arm is the shipped-geometry run, and it is where the digest
    half of this proof belongs (``runtimes/megatron/tests/test_nn_stage_parity_cpu.py`` splits the
    same proof along the same line, for the same reason).

    What is compared instead is everything the fold would read BEFORE the registry: which ops the
    composition runs, which impl each names, and the inputs each was built with. The one thing left
    to the kernel arm is the twin-class equivalence, and the test below names every op that needs
    one so a fourth cannot appear unremarked.
    """
    out: dict[str, tuple[str, tuple]] = {}
    for record in records_from_tree(model):
        # The placement's own byte movement is out of the shared digest on BOTH sides
        # (``checks/execution.PLACEMENT_SCOPED``), which is what lets a TP=1 trainer compare equal
        # to a TP=8 engine. It is dropped here for the same reason and not as a convenience: two
        # sites legitimately record different inputs for one such op -- the mixture's fc1 wire is a
        # gradient sum where the mixer's is a sequence gather -- so a fold that kept them would have
        # no single entry to state and would be comparing something the handshake does not.
        if record.op in PLACEMENT_SCOPED:
            continue
        inputs = () if record.inputs is None else tuple(sorted(record.inputs.items(), key=lambda kv: kv[0]))
        if record.op in out and out[record.op] != (record.impl, inputs):
            raise AssertionError(f"{record.op} folds two ways in one model: {out[record.op]} vs {record.impl}")
        out[record.op] = (record.impl, inputs)
    return out


#: The ops an ENGINE binds and a trainer resolves for itself -- the closed set of this tier's
#: injection points, and the ops their callables own:
#:
#: ``attention.core.gqa``      the paged core, against the trainer's stateless varlen one.
#: ``gdn.core``                the cpr core, plus ``gdn.l2norm``, ``gdn.gating`` and ``conv.short``,
#:                             which it computes in kernel and therefore owns.
#: ``logprobs.lm_head_slice``  the rows the sampler selected, against every row.
#:
#: Only TWO of them end up naming a different impl from the trainer's, and the other four are the
#: point of the port: they are resolved through the same family facade on both sides, so the engine
#: names the kernel the arch selected rather than a placeholder of its own, and there is nothing for
#: a peer comparison to read as a difference. See :data:`DIFFERING_OPS`.
ENGINE_BOUND_OPS = frozenset(
    {"attention.core.gqa", "gdn.core", "gdn.l2norm", "gdn.gating", "conv.short", "logprobs.lm_head_slice"}
)

#: The engine-bound ops whose impl id a trainer would not have named, and the whole of that list.
#: Each is in the registry's ``attention.varlen_ns1`` / ``logprobs.row_select`` twin class, which is
#: the declaration that the two members compute the same bits with different state or different rows
#: arriving.
DIFFERING_OPS = frozenset({"attention.core.gqa", "logprobs.lm_head_slice"})


# ---- how a deployment asks for the tier -----------------------------------------------------------


def test_the_tier_is_a_deployment_declaration_and_defaults_to_the_stack():
    """No folder named, no component tier. Nothing here resolves one from the checkpoint.

    That absence is the point: ``models/__init__.py`` routes a checkpoint to the folder whose
    ``config.py`` imports it, and that routing has NOT been extended to the component tier, because
    extending it flips the fleet default and needs SGLang in the same change. Until then a
    deployment says which folder it means -- the same way the trainer's caller says it by
    constructing the model -- and a deployment that says nothing gets the incumbent.
    """
    from types import SimpleNamespace

    from isoexec.runtimes.engine_surface import SurfaceError
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY, component_model_folder

    assert component_model_folder(SimpleNamespace(additional_config=None)) is None
    assert component_model_folder(SimpleNamespace(additional_config={})) is None
    assert component_model_folder(SimpleNamespace(additional_config={"isoexec": {}})) is None
    folder = "isoexec.models.qwen3_5_35b_experimental"
    named = SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: folder}})
    assert component_model_folder(named) == folder
    with pytest.raises(SurfaceError, match=COMPONENT_MODEL_KEY):
        component_model_folder(SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: True}}))


# ---- what the engine owes, and that it supplied all of it -----------------------------------------


def test_the_engine_leaves_no_slot_waiting_on_a_verb(arms):
    """``attach_core`` and the two head stages are the whole of the engine's side of the contract.

    An unfilled slot whose verb is not ``nothing does:`` is a stage nobody supplied, and
    ``records_from_tree`` refuses one by site and slot before it folds anything. Asserting it here
    makes the refusal a statement about the ADAPTER rather than a surprise inside the digest.
    """
    _trainer, engine = arms
    owed = {
        site: {slot: verb for slot, verb in slots.items() if not verb.startswith("nothing does:")}
        for site, slots in verify_placed(engine).items()
    }
    still_owed = {site: slots for site, slots in owed.items() if slots}
    assert not still_owed, still_owed


def test_the_gdn_core_settles_the_convolution_it_computes(arms):
    """The attached core says it reads the paged conv window, so the row runs no standalone conv.

    And it must name the convolution the TRAINER resolved: the owned record's twin class is looked
    up on that impl id, so a core that claimed a different conv would digest as a different op at a
    site that computes the same bits.
    """
    trainer, engine = arms
    trainer_conv = {
        slots["conv"].impl for slots in resolved_ops(trainer).values() if "conv" in slots
    }
    assert trainer_conv, "the trainer fixture resolved no standalone convolution"
    engine_conv = set()
    for site, slots in resolved_ops(engine).items():
        core = slots.get("core")
        if core is None or "conv.short" not in core.owns:
            continue
        engine_conv.add(core.owns["conv.short"])
        assert "conv" not in slots, f"{site}: the core owns conv.short and a standalone conv is also bound"
    assert engine_conv == trainer_conv, f"engine {sorted(engine_conv)} vs trainer {sorted(trainer_conv)}"


# ---- the acceptance test -------------------------------------------------------------------------


def test_the_two_component_arms_run_the_same_set_of_ops(arms, capsys):
    """The op-id sets, subtracted both ways. This is the half of the acceptance test a CPU can take.

    An op present on one peer and absent on the other is the shape the tier gap has (see the last
    test), and it is the shape that makes a handshake fail loudly. Here it must be empty.
    """
    trainer, engine = arms
    left, right = _composition(trainer), _composition(engine)
    only_trainer, only_engine = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    with capsys.disabled():
        print(
            f"\n  component trainer {len(left)} ops vs component engine {len(right)} ops: "
            f"only_trainer={only_trainer} only_engine={only_engine}"
        )
    assert not only_trainer and not only_engine, (only_trainer, only_engine)


def test_only_the_engine_owned_ops_are_bound_differently(arms, capsys):
    """Every op the two arms name a different impl for is one this tier hands to an engine adapter.

    The complement is what this really asserts: for every OTHER op -- the projections, the norms,
    the rope, the residual joins, the router, the experts, the combine, the leaf trees, the head
    GEMM -- the two arms resolved the same impl with the same inputs, because they asked the same
    family facade the same question. That is the property the port exists to produce, and it is why
    the two sides can be compared at all.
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
        "leaves to an adapter, or an op such a slot's callable owns. A member joining or leaving it "
        "is a change to what an engine is, not a detail",
    )
    assert identical, "the two arms agreed on nothing, so this comparison proves nothing"
    # The four engine-bound ops that are NOT in the differing set are the port's whole point: the
    # engine asked the family facade the same question the trainer asked, so it named the kernel the
    # arch selected instead of a placeholder of its own. Asserted as a presence in the IDENTICAL
    # list, because that is where a reader looks for it.
    assert ENGINE_BOUND_OPS - DIFFERING_OPS <= set(identical), sorted(
        (ENGINE_BOUND_OPS - DIFFERING_OPS) - set(identical)
    )

    # THE TWIN-CLASS HALF IS NOT TAKEN HERE, and the reason is the arch this file pins. Reading a
    # family's ``IMPLS`` is what triggers its arch selection (``core/registry_build.declare_into``),
    # so a registry built under the non-accelerator pin declares only what a non-accelerator host
    # ships -- and three of the four differing pairs have a plain-torch id on the trainer side that
    # no ``spec.py`` declares, deliberately, so that a reference can never compare equal to the
    # kernel it is a reference for. On an accelerator every id above is declared and the pairs fold
    # through their twin classes into one digest; that is the shipped-geometry arm of this proof.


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


# ---- why the tiers do not agree, as a number -----------------------------------------------------


def test_the_stack_engine_table_carries_ops_this_model_never_resolves(arms, cfg, capsys):
    """The measured cause of the tier gap: a WHOLE-HOST table states ops no site of this model has.

    Not a defect of either tier, and not something this port fixes by removing an entry: a table
    describes what the HOST can serve and a tree describes what the MODEL resolved. It is why a
    component trainer and a Stack engine cannot hand-shake, which is why flipping one side without
    the other would fail loudly, and it is the number that says the gap is exactly this and nothing
    else hiding behind it.
    """
    from isoexec.ops.reference import reference_table
    from isoexec.runtimes.vllm.wrapper import engine_op_table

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
            f"  Stack engine table {len(left)} ops vs component engine {len(right)} ops: "
            f"only_stack={only_stack} only_component={only_component}"
        )
    assert only_stack, "the table carried no op this model leaves unresolved; the tier gap is elsewhere"
    assert not only_component, only_component
