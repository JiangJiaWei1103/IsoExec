"""What "a trainer and an engine on the component tier fold to the same composition" MEANS.

Two files state it -- ``runtimes/vllm/tests/test_nn_engine_tier_cpu.py`` and
``runtimes/sglang/tests/test_nn_engine_tier_cpu.py`` -- and they stay two files on purpose: what
each proves is that ITS host's ``_bind`` installs that composition, and the two hosts bind through
different objects (SGLang's core goes through ``RadixAttention`` into a registered attention
backend, vLLM's through its own paged layer, and their state layers key on different slot-id
sources). A shared fixture would have to pick one host's helpers, and the other host's port would
then be proven by a file that never calls it.

What is NOT host-specific is the acceptance test itself, and it lives here. Two transcriptions of
one comparison is two places for the comparison to weaken -- and a comparison that weakens on one
side only is invisible, because the other side still passes.
"""

from __future__ import annotations

from isoexec.checks.execution import PLACEMENT_SCOPED, records_from_tree
from isoexec.nn import inventory, resolved_ops, verify_placed
from isoexec.schema import sub_tensor_table

#: The ops an ENGINE binds and a trainer resolves for itself: the closed set of this tier's
#: injection points, and the ops their callables own. One list for both hosts, because it is a
#: property of ``isoexec.nn`` and not of either engine. Four of the six are NOT expected to differ
#: -- that is the point of the port: the engine asks the same family facade the same question, so
#: it names the kernel the arch selected rather than a placeholder of its own.
ENGINE_BOUND_OPS = frozenset(
    {"attention.core.gqa", "gdn.core", "gdn.l2norm", "gdn.gating", "conv.short", "logprobs.lm_head_slice"}
)

#: The engine-bound ops whose impl id a trainer would not have named, and the whole of that list.
#: Each is in the registry's ``attention.varlen_ns1`` / ``logprobs.row_select`` twin class, which is
#: the declaration that the two members compute the same bits with different state or different
#: rows arriving.
DIFFERING_OPS = frozenset({"attention.core.gqa", "logprobs.lm_head_slice"})


def composition(model) -> dict[str, tuple[str, tuple]]:
    """``{op id: (impl id, the inputs the fold would digest)}`` for a placed component tree.

    The digest's OWN fold is not taken, and that is deliberate rather than a shortcut. Folding
    needs the registry to answer for every ``(op, impl)`` pair, and a REFERENCE composition has no
    answer by design: ``ops/reference.py`` states each op in plain torch under an id no ``spec.py``
    declares, precisely so a reference can never compare equal to the kernel it is a reference for.
    That admission is keyed on the reference PROVIDER, and an owned record inherits the provider of
    the callable that owns it -- so the engine's fused GDN core, whose provider is the host, names
    a reference convolution and the fold refuses the pair. On an accelerator every impl is declared
    and the fold runs; that arm is the shipped-geometry run, and it is where the digest half of the
    proof belongs (``runtimes/megatron/tests/test_nn_stage_parity_cpu.py`` splits the same proof
    along the same line, for the same reason).

    What is compared instead is everything the fold would read BEFORE the registry: which ops the
    composition runs, which impl each names, and the inputs each was built with.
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


def assert_no_slot_is_waiting(engine) -> None:
    """``attach_core`` and the two head stages are the whole of the engine's side of the contract.

    An unfilled slot whose verb is not ``nothing does:`` is a stage nobody supplied, and
    ``records_from_tree`` refuses one by site and slot before it folds anything. Asserting it here
    makes the refusal a statement about the ADAPTER rather than a surprise inside the digest.
    """
    owed = {
        site: {slot: verb for slot, verb in slots.items() if not verb.startswith("nothing does:")}
        for site, slots in verify_placed(engine).items()
    }
    still_owed = {site: slots for site, slots in owed.items() if slots}
    assert not still_owed, still_owed


def assert_the_core_settles_the_convolution(trainer, engine) -> None:
    """The attached core says it reads the paged conv window, so the row runs no standalone conv.

    And it must name the convolution the TRAINER resolved: the owned record's twin class is looked
    up on that impl id, so a core that claimed a different conv would digest as a different op at a
    site that computes the same bits. The vLLM port measured what spelling an id instead of asking
    the family facade costs: three per-op differences out of twenty-one, at sites running the
    identical kernel.
    """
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


def assert_the_arms_run_the_same_ops(trainer, engine, capsys, *, host: str) -> None:
    """The op-id sets, subtracted both ways. This is the half of the acceptance test a CPU can take.

    An op present on one peer and absent on the other is the shape a tier gap has, and it is the
    shape that makes a handshake fail loudly hours into a run. Here it must be empty.
    """
    left, right = composition(trainer), composition(engine)
    only_trainer, only_engine = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    with capsys.disabled():
        print(
            f"\n  component trainer {len(left)} ops vs component {host} engine {len(right)} ops: "
            f"only_trainer={only_trainer} only_engine={only_engine}"
        )
    assert not only_trainer and not only_engine, (only_trainer, only_engine)


def assert_only_the_adapter_ops_differ(trainer, engine, capsys) -> None:
    """Every op the two arms name a different impl for is one this tier hands to an engine adapter.

    The complement is what this really asserts: for every OTHER op -- the projections, the norms,
    the rope, the residual joins, the router, the experts, the combine, the leaf trees, the head
    GEMM -- the two arms resolved the same impl with the same inputs, because they asked the same
    family facade the same question. That is the property the port exists to produce, and it is why
    the two sides can be compared at all.

    THE TWIN-CLASS HALF IS NOT TAKEN HERE, and the reason is the arch these files pin. Reading a
    family's ``IMPLS`` is what triggers its arch selection (``core/registry_build.declare_into``),
    so a registry built under the non-accelerator pin declares only what a non-accelerator host
    ships -- and three of the four differing pairs have a plain-torch id on the trainer side that no
    ``spec.py`` declares, deliberately, so that a reference can never compare equal to the kernel it
    is a reference for. On an accelerator every id above is declared and the pairs fold through
    their twin classes into one digest; that is the shipped-geometry arm of this proof.
    """
    left, right = composition(trainer), composition(engine)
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
    # Asserted as a PRESENCE in the identical list, because that is where a reader looks for it.
    assert ENGINE_BOUND_OPS - DIFFERING_OPS <= set(identical), sorted(
        (ENGINE_BOUND_OPS - DIFFERING_OPS) - set(identical)
    )


def assert_inventory_is_the_vocabulary(engine, cfg, capsys) -> None:
    """``nn.inventory`` replaces ``sub_tensor_table``, and the weight sync reads it."""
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
