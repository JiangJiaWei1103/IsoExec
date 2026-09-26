"""The ACCELERATOR arm of this folder: what the tier resolves when the arch has proven kernels.

``conftest.py`` pins ``ops/_dispatch.ARCH`` to the non-accelerator sentinel for every file here,
because the rest of the folder compares the nn tier's composition against ``ops/reference.py``
bit for bit, and that comparison is only defined where the reference is what fills the slots. A pin
that nothing checks is a subject nobody stated: the suite would go green on a laptop and red on the
8xH100 node it is meant to guard, and nothing would say which of the two was the intended reading.

This file states the other half. It undoes the pin for itself and asserts, at the arch the pin
removes, that:

* every op a shipped component resolves RESOLVES -- to a real kernel, under an impl id some
  ``ops/*/spec.py`` declares, with a declared version and a provider naming the package that served
  it, and never to ``ops.reference``;
* the resolution reaches a whole component's ``apply_placement``, not one op id at a time;
* the seam that CHOOSES rather than refuses -- ``collectives.row_parallel`` -- still takes the
  kernel on the accelerator and the plain-torch leaf tree on the reference host;
* and that the four things a resolver must refuse still refuse, BY NAME: a gamma convention nothing
  on this arch states, a normalized width recipe v1 has no forward for, an op id no family serves,
  and a fact a family does not take.

This file replaces ``test_accelerator_refusal_cpu.py``, whose subject was the placeholder refusal
the tier raised before migration step 2 (``docs/nn-component-api.md`` section 9). That refusal is
gone because the resolvers it pointed at now exist; what survives it is the principle -- a
composition never silently downgrades to a torch reference on hardware that has a proven kernel --
and the tests below are that principle stated the other way round.
"""

from __future__ import annotations

import pytest

from isoexec.core.arch import NON_ACCELERATOR_ARCH, is_accelerator_arch
from isoexec.nn import SeamError, Seams, _resolve, _seams
from isoexec.nn._resolve import OpResolutionError
from isoexec.nn.tests import _fixtures as F

#: The arch of the node these proofs run on. Any real accelerator tag would do; this is the one the
#: fleet has, and ``ops/_dispatch.FAMILIES`` declares a package for it on every dispatched family.
ACCELERATOR = "sm90"

#: One op per resolution PATH, with the facts that select it, and the impl each must come back with.
#: An arch-dispatched family (a package named by ``_dispatch.FAMILIES``) and the families with no
#: arch table at all, whose one implementation the host installs process-wide, reach different
#: branches of ``_resolve.accelerator_provider``, and both must resolve.
DISPATCHED: tuple[tuple[str, dict, str], ...] = (
    ("norms.rms.pre_attn", {"convention": "rms_zero_centered", "facts": {"width": 256}}, "sm90_rms_v1"),
    ("norms.gated_out", {"convention": "gated_rms_zero_centered", "facts": {"width": 128}}, "sm90_gated_v1"),
    ("moe.combine", {}, "pik_leaf_tree"),
    ("conv.short", {}, "sm90_cuda_v1"),
    ("gdn.core", {}, "cuda_recurrence_v1"),
    ("logprobs.log_softmax", {}, "sm90_online_leaf8_v1"),
    ("moe.expert_mlp", {}, "cuda_wgmma_v1"),
)
UNTABLED: tuple[tuple[str, dict, str], ...] = (
    ("mm", {}, "triton_batch_invariant"),
    ("attention.core.gqa", {}, "varlen_custom"),
    ("attention.gate", {"facts": {"gate": "sigmoid"}}, "compiled_sigmoid_gate_fp32"),
    ("residual.add.attn", {}, "eager"),
    ("embed.lookup", {}, "eager"),
    ("mlp.act", {}, "eager"),
    ("logprobs.head", {}, "eager"),
)


@pytest.fixture
def on_accelerator(monkeypatch):
    """Undo ``conftest.py``'s pin for one test: resolve as the 8xH100 node resolves.

    Patching the same ONE attribute the fixture patched, so this file exercises the seam it is
    asserting rather than a second path to the same answer.
    """
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", ACCELERATOR)
    return ACCELERATOR


def test_the_folder_pin_is_in_effect_and_has_exactly_one_attribute():
    """``conftest.py`` pinned ``_dispatch.ARCH``; ``live_arch`` must be reading that same attribute.

    If these ever part, a composition can be half pinned -- the dispatched families answering for
    the sentinel and the untabled ones for the real device -- which is a table no host ever runs.
    """
    from isoexec.ops import _dispatch

    assert _resolve.live_arch() == _dispatch.ARCH == NON_ACCELERATOR_ARCH
    assert not is_accelerator_arch(_resolve.live_arch())
    assert _resolve.accelerator_provider("mm") is None


@pytest.mark.parametrize(("op", "asked", "impl"), DISPATCHED + UNTABLED, ids=[o for o, _, _ in DISPATCHED + UNTABLED])
def test_every_op_a_component_resolves_takes_a_real_kernel_on_an_accelerator(op, asked, impl, on_accelerator):
    """The resolution, on both paths. This is what the folder pin removes."""
    assert _resolve.accelerator_provider(op) is not None
    resolved = _resolve.resolve(op, site="lm.layers.0.mixer", **asked)
    assert resolved.op == op
    assert resolved.impl == impl
    # Never the plain-torch statement, and never a fabricated version: the id is declared, so the
    # registry has a version for it, and a record with `version=None` could not be a kernel's.
    assert resolved.provider != _resolve.REFERENCE_PROVIDER
    assert resolved.provider.startswith("ops.")
    assert resolved.version == 1
    assert callable(resolved.fn)


def test_the_declared_version_is_read_off_the_registry_and_not_invented(on_accelerator):
    """An impl id this tier invented would not be REFUSED by the registry -- it would reach a peer
    comparison as a per-op difference at a site nobody was looking at. So the version comes out of
    the declaration, and a pair nothing declares refuses before anything runs."""
    from isoexec.core.registry_build import build_registry
    from isoexec.ops._resolve import ResolutionError, declared_version

    registry = build_registry()
    for op, asked, impl in DISPATCHED + UNTABLED:
        resolved = _resolve.resolve(op, site="lm.layers.0.mixer", **asked)
        assert registry.get_op(op).impls[resolved.impl].version == resolved.version
    with pytest.raises(ResolutionError, match="no ops/\\*/spec.py declares"):
        declared_version("norms.rms.pre_attn", "invented_here", site="lm.layers.0.pre_attn_norm")


def test_a_whole_component_resolves_at_apply_placement(on_accelerator):
    """Not per-op luck: placing a component on the accelerator arch fills every slot with a kernel."""
    attn = F.component(F.spec())
    attn.apply_placement(F.placement(), site=F.SITE)
    resolved = attn.slots.resolved()
    assert {slot for slot in resolved} == {
        "mm", "qk_rope", "core", "gate", "row_parallel", "tp_copy", "kv_gather", "cp_gather"
    }
    assert all(r.provider != _resolve.REFERENCE_PROVIDER for r in resolved.values())
    # The fused q/k-norm-plus-rope kernel owns BOTH op ids, so the q/k norm has no slot of its own
    # and the stage says so -- the same shape `rope_sm90/integration.bind` gives a host table.
    stage = resolved["qk_rope"]
    assert stage.op == "norms.qk" and stage.impl == "sm90_qk_norm_rope_v1"
    assert stage.fn.owns == {"norms.qk": "sm90_qk_norm_rope_v1", "rope.apply": "sm90_qk_norm_rope_v1"}
    assert attn.slots.unfilled()["qk_norm"].fill_verb.startswith("nothing does:")


@pytest.mark.parametrize("convention", ("rms_zero_centered", "rms"))
def test_an_rms_norm_takes_the_kernel_on_the_accelerator_and_the_reference_off_it(convention, monkeypatch):
    """The pilot family, end to end and in both directions, on ONE component instance.

    The same ``nn.RMSNorm``, constructed once per convention and placed twice: on ``sm90`` its slot
    holds ``norms_sm90``'s recipe v1 and on the non-accelerator sentinel it holds
    ``ops/reference.py``'s plain torch. Both gamma conventions resolve on both arms, because a
    convention is two functions of one checkpoint rather than a flag -- and the two arms can never
    compare equal, because the reference's impl id is declared by no ``spec.py`` and carries no
    version.
    """
    from isoexec.nn import RMSNorm
    from isoexec.ops import _dispatch

    def place_fresh(arch: str):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        norm = RMSNorm(hidden=256, eps=1e-6, convention=convention, role="pre_attn")
        norm.apply_placement(F.placement(), site="lm.layers.0.pre_attn_norm")
        return norm.slots.resolved()["norm"]

    kernel = place_fresh(ACCELERATOR)
    assert (kernel.impl, kernel.version) == ("sm90_rms_v1", 1)
    assert kernel.provider == "ops.norms.norms_sm90"
    assert dict(kernel.inputs) == {"eps": 1e-6, "convention": convention}

    reference = place_fresh(NON_ACCELERATOR_ARCH)
    expected = {"rms_zero_centered": "ref.rms_zero_centered", "rms": "ref.rms"}[convention]
    assert (reference.impl, reference.version, reference.provider) == (
        expected, None, _resolve.REFERENCE_PROVIDER
    )
    assert dict(reference.inputs) == dict(kernel.inputs), "the record is the same; the kernel is not"
    assert reference.impl != kernel.impl, "the two arms must not be able to compare equal"


def test_a_row_with_no_qk_norm_takes_the_standalone_rotation(on_accelerator):
    """The other branch of the same statement: with nothing to fuse, the rope seam's table recipe
    binds ``rope.apply`` and the q/k norm slot is empty because the ROW has none."""
    attn = F.component(F.spec(qk_norm=None))
    attn.apply_placement(F.placement(), site=F.SITE)
    stage = attn.slots.resolved()["qk_rope"]
    assert (stage.op, stage.impl) == ("rope.apply", "sm90_table_v1")
    assert stage.fn.owns == {"rope.apply": "sm90_table_v1"}
    assert attn.slots.unfilled()["qk_norm"].fill_verb == "nothing does: this row has no q/k norm"


def test_the_row_parallel_seam_chooses_the_kernel_the_moment_an_arch_serves_it(on_accelerator):
    """``collectives.row_parallel`` is the seam that SELECTS rather than refuses, so it is the one
    place where hiding the GPU silently changed which function a component runs.

    Pinned, the slot takes ``ops/reference.py``'s own ``ref.leaf_tree`` -- an impl id no
    ``spec.py`` declares, so it can never digest equal to the kernel it is a reference for. On the
    accelerator arch it takes the declared ``pik_tree``. Nothing about the placement changes; only
    the arch does, which is exactly the difference the folder pin was silently making.
    """
    from isoexec.ops import _dispatch

    placement = F.placement()
    live = Seams(placement, F.SITE).row_parallel()
    assert (live.impl, live.provider) == ("pik_tree", _seams.PROVIDER)
    assert live.version == 1

    monkey = _dispatch.ARCH
    assert monkey == ACCELERATOR
    _dispatch.ARCH = NON_ACCELERATOR_ARCH
    try:
        pinned = Seams(placement, F.SITE).row_parallel()
    finally:
        _dispatch.ARCH = monkey
    assert (pinned.impl, pinned.provider, pinned.version) == ("ref.leaf_tree", _resolve.REFERENCE_PROVIDER, None)
    assert pinned.impl != live.impl, "the two arms must not be able to compare equal"


def test_the_sequence_parallel_form_of_the_tree_is_the_kernel_here_and_a_refusal_there(on_accelerator):
    """The SAME statement for the reduce-scatter layout, which used to be chosen ABOVE the arch
    question and so recorded ``pik_tree_rs`` from a plain-torch composition.

    ``pik_tree_rs`` shares the twin class ``collectives.row_parallel.pik_tree`` with the all-reduce
    form -- the declaration saying the two are one fixed tree read in two directions -- so a
    reference recording it landed in the kernel's class exactly as ``pik_tree`` would have. There is
    no plain-torch reduce-scatter to fall back to, so the reference host refuses.
    """
    from isoexec.ops import _dispatch

    from . import _moe_fixtures as MF

    placement = MF.placement(tp=2, sp=True)  # the SP degree lives on the mixture fixture's placement
    live = Seams(placement, F.SITE).row_parallel()
    assert (live.impl, live.provider, live.version) == ("pik_tree_rs", _seams.PROVIDER, 1)

    monkey = _dispatch.ARCH
    _dispatch.ARCH = NON_ACCELERATOR_ARCH
    try:
        with pytest.raises(SeamError, match="no plain-torch statement"):
            Seams(placement, F.SITE).row_parallel()
    finally:
        _dispatch.ARCH = monkey


# -- what a resolver must refuse -------------------------------------------------------------------


def test_a_gamma_convention_nothing_on_this_arch_states_refuses_by_name(on_accelerator):
    """The +-1 checkpoint-mapping bug class. A plain-gamma q/k norm is stated by no package on this
    arch, so asking for one refuses rather than running the zero-centred kernel over gamma."""
    with pytest.raises(OpResolutionError) as exc:
        _resolve.resolve("norms.qk", site=F.SITE, inputs={"eps": 1e-6}, convention="rms")
    message = str(exc.value)
    assert "norms.qk" in message and "'rms'" in message and "rms_zero_centered" in message
    assert F.SITE in message, "the refusal names the site that asked"


def test_a_width_the_recipe_has_no_forward_for_refuses_by_name(on_accelerator):
    """The same refusal ``norms_sm90/integration.bind`` raises when it checks a model's widths:
    a 32-wide GDN out-norm has no SM90 norm, and the eager torch statement is a different rounding
    schedule rather than a fallback."""
    with pytest.raises(OpResolutionError) as exc:
        _resolve.resolve(
            "norms.gated_out", site=F.SITE, convention="gated_rms_zero_centered", facts={"width": 32}
        )
    message = str(exc.value)
    assert "norms.gated_out" in message and "32" in message and "no forward for width" in message


def test_an_op_id_no_family_serves_refuses_and_names_the_families_that_do(on_accelerator):
    with pytest.raises(OpResolutionError, match="no ops family resolves op id"):
        _resolve.resolve("quant.block_fp8", site=F.SITE)


def test_a_fact_a_family_does_not_take_refuses_rather_than_being_ignored(on_accelerator):
    """A fact nobody reads is a decision nobody made. Silently dropping it is how a caller believes
    it selected something it did not."""
    with pytest.raises(OpResolutionError) as exc:
        _resolve.resolve("residual.add.attn", site=F.SITE, facts={"rounding": "fp32"})
    assert "rounding" in str(exc.value)


def test_the_reference_arm_is_untouched_by_any_of_this():
    """The pin is still in effect for this test, and the reference composition still resolves --
    the accelerator arm is an addition, not a replacement."""
    resolved = _resolve.resolve(
        "norms.rms.pre_attn", site=F.SITE, inputs={"eps": 1e-6}, convention="rms_zero_centered",
        facts={"width": 256},
    )
    assert (resolved.impl, resolved.provider, resolved.version) == (
        "ref.rms_zero_centered", _resolve.REFERENCE_PROVIDER, None
    )
    assert dict(resolved.inputs) == {"eps": 1e-6, "convention": "rms_zero_centered"}


# -- what the digest can and cannot see ------------------------------------------------------------


#: Input keys a placed component records that the execution fold does NOT hash, each with the one
#: reason it is admitted. The list is written out rather than derived, because "which decisions can
#: a peer comparison not see" is the property this whole tier exists to keep short: a key that
#: appears here and in neither category is a difference two trainers can hold and digest identically.
#:
#: They are hashed only when the impl DECLARES them (``checks/execution._digested_inputs`` filters
#: on the declaration, and hashes an undeclared pair whole). So an entry below is a value recorded
#: beside a DECLARED impl that declares something else.
#:
#: MODEL CONFIGURATION -- compared by ``checks/config.py``, not by the execution digest, because it
#: is not a decision a composition makes but the model both sides agreed to run.
CONFIGURATION = frozenset({"top_k", "routed_scale", "gated", "routing"})

#: PLACEMENT COORDINATES -- values the implementation is PROVEN independent of, which is the proof
#: speaking rather than an omission. The fixed leaf tree's result is a function of ``leaves`` and
#: ``leaf_dtype`` (declared, hashed) and not of how many ranks own them, which is what lets a TP=1
#: trainer compare bitwise equal to a TP=8 engine; the combine folds a token's k terms in ascending
#: GLOBAL expert id (``ops/moe/spec.py::COMBINE_ORDER``) precisely so that an EP split cannot
#: reorder the sum. ``seams`` names which wires were handed to a binding, which is the same
#: statement again: which collective ran where, not what it computed.
COORDINATES = frozenset({"tp", "etp", "ep", "ep_movement", "fc2_leaves_local", "dispatch_shard", "seams"})


def _unhashed(model, registry) -> dict[str, list[str]]:
    """``{input key: the declared (op, impl) that recorded it}`` for the keys the fold drops."""
    from isoexec.checks.execution import PLACEMENT_SCOPED, records_from_tree

    out: dict[str, set[str]] = {}
    for record in records_from_tree(model):
        if record.op in PLACEMENT_SCOPED or record.inputs is None:
            continue  # scoped out of the shared digest on both sides, or an owned record
        spec = registry.get_op(record.op).impls.get(record.impl) if registry.has_op(record.op) else None
        if spec is None:
            continue  # an undeclared pair is hashed WHOLE, so nothing it records is dropped
        for key in record.inputs:
            if key not in spec.inputs:
                out.setdefault(key, set()).add(f"{record.op}:{record.impl}")
    return {key: sorted(where) for key, where in sorted(out.items())}


@pytest.mark.parametrize(
    ("label", "placement"),
    [
        ("tp1", {}),
        ("ep2", {"ep": 2, "shared": False}),
        ("etp4", {"tp": 4}),
        ("sp", {"tp": 2, "sp": True}),
        # The engine, where the combine owns both fc2 trees. The layout is held to the SAME bar as
        # every other placement and is given no category of its own: it records the ``owner_group``
        # seam NAME (already a coordinate, like every other "which wire ran where") and nothing
        # else. A ``tree_site`` beside it would be a reduction layout the fold drops, which is the
        # case this test exists to refuse -- so what says the two layouts compute the same bits is
        # the owner kernel's per-geometry compare, not a key in the record.
        ("engine_owner_etp4", {"tp": 4, "side": "engine"}),
    ],
)
def test_no_placed_mixture_records_a_decision_the_digest_cannot_see(on_accelerator, label, placement):
    """The completeness half of the record: everything a site supplies is hashed, or is named here.

    ``checks/execution._fold`` hashes the DECLARED inputs of the selected impl and drops the rest,
    so an undeclared key on a declared impl is invisible to a peer -- and the owner-combine
    machinery once carried three such keys (``deferred``, ``deferred_root`` and a ``tree_site``)
    that named a reduction layout no battery had compared. Two peers with different layouts
    digested identically and nothing said they were the same bits.

    The layout is back (``nn/moe.py``, "THE OWNER COMBINE IS THE OTHER PLACE THAT TREE CAN RUN") and
    the keys are not, which is why ``engine_owner_etp4`` is one of the cases below: the mixture
    records the seam NAME and no more, and what says the two layouts agree is the owner kernel's
    int16 compare against the composition it replaces, taken on the live operand at every geometry
    and agreed across the group.

    This is the test that keeps that from coming back by accident. It is not a restatement of the
    fold: the fold decides what to hash, and this decides what a component is allowed to record
    without it. A new input key fails here until somebody writes down which of the two reasons
    admits it, and neither reason can be given for a layout.
    """
    from isoexec.core.registry_build import build_registry

    from . import _moe_fixtures as MF

    shared = placement.pop("shared", True)
    moe = MF.component(MF.spec(shared_intermediate=MF.SHARED_INTERMEDIATE if shared else 0))
    moe.apply_placement(MF.placement(**placement), site=MF.SITE)
    unhashed = _unhashed(moe, build_registry())
    unexplained = {key: where for key, where in unhashed.items() if key not in CONFIGURATION | COORDINATES}
    assert not unexplained, (
        f"{label}: these inputs are recorded beside a declared impl that does not declare them, so "
        f"the execution digest drops them and two peers differing in them compare EQUAL: {unexplained}"
    )
    # Not vacuous: the walk has to have SEEN the keys the placement is about.
    expected = {
        "ep2": {"ep", "ep_movement"},
        "etp4": {"etp", "fc2_leaves_local", "seams"},
        "engine_owner_etp4": {"etp", "fc2_leaves_local", "seams"},
    }.get(label, set())
    assert expected <= set(unhashed), f"{label}: the walk never reached {expected - set(unhashed)}"


#: The ops a mixture row states. The engine and the trainer must hash EQUAL on every one of them --
#: ``collectives.tp_copy`` is left out because it is the one place they legitimately differ (an
#: engine holds no gradients, so it wires no input-gradient sum and records ``none``).
MIXTURE_OPS = (
    "collectives.row_parallel",
    "moe.combine",
    "moe.expert_mlp",
    "moe.route_mechanics",
    "moe.route_score",
    "moe.shared_expert",
)


def test_the_engine_mixture_owns_its_fc2_trees_at_the_combine_and_still_digests_as_the_trainer(on_accelerator):
    """The engine's three recipes, the wiring they imply, and the digest that must NOT move with them.

    ``ops/moe/resolve.py`` selects the fused O2 router, the owner combine and the owner-aware shared
    expert at ``side="engine"``. Two of the three keep the impl id the trainer resolved, because the
    function is unchanged; the router's MOVES, to ``fused_o2``. This asserts both halves and then the
    thing that makes the asymmetry legal at all: at the same degrees the two sides produce the SAME
    per-op digest at every mixture op, because ``fused_o2`` and ``deterministic_sorted_topk`` are one
    twin class and the deferral is recorded as a seam name rather than as arithmetic.

    The wiring is asked of the CALLABLES, not of a flag: the shared expert's row-parallel seam is the
    partial-only one, the expert region's wrapper says ``|deferred``, and the combine carries the
    ``owner_group`` seam. A case that asserted only the digest would pass just as happily if the
    engine had quietly kept the in-place trees, which is the regression this whole file is about.
    """
    from isoexec.checks.execution import per_op_digests, records_from_tree

    from . import _moe_fixtures as MF

    def placed(side):
        moe = MF.component(MF.spec())
        moe.apply_placement(MF.placement(tp=4, side=side), site=MF.SITE)
        return moe

    trainer, engine = placed("trainer"), placed("engine")
    t_slots, e_slots = trainer.slots.resolved(), engine.slots.resolved()

    assert t_slots["route_select"].impl == "deterministic_sorted_topk"
    assert e_slots["route_select"].impl == "fused_o2"
    for slot in ("combine", "shared_expert"):
        assert e_slots[slot].impl == t_slots[slot].impl, slot

    # The trainer keeps the in-place trees; the engine hands both to the combine.
    assert not getattr(t_slots["shared_row_parallel"].fn, "partial_only", False)
    assert getattr(e_slots["shared_row_parallel"].fn, "partial_only", False)
    assert "owner_group" not in (t_slots["combine"].inputs.get("seams") or ())
    assert e_slots["combine"].inputs["seams"] == ("owner_group",)
    assert not t_slots["expert_mlp"].fn.__name__.endswith("|deferred")
    assert e_slots["expert_mlp"].fn.__name__.endswith("|deferred")

    t_digest, e_digest = per_op_digests(records_from_tree(trainer)), per_op_digests(records_from_tree(engine))
    assert set(MIXTURE_OPS) <= set(t_digest) & set(e_digest), "the walk never reached the mixture's ops"
    assert {op: t_digest[op] for op in MIXTURE_OPS} == {op: e_digest[op] for op in MIXTURE_OPS}


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
