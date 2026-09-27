"""L0 (CPU): the component tier's context-parallel contract -- the seam it builds, and what it refuses.

WHAT WAS WRONG

A context-parallel cut gives each rank a SUBSET of a request's tokens. Dense softmax attention is
the one kind the fleet qualifies it for, and the qualification is a SEAM: ``collectives.cp_gather``
(``all_gather_unzigzag_fwd_sum_rs_bwd``) in front of the core, which gathers the full sequence,
undoes the zigzag assignment and keeps this rank's rows -- so that cp>1 and cp=1 evaluate the
identical attention row (``ops/collectives/spec.py::CP_LAYOUT``).

This tier once built no such seam. ``nn/attention.py`` did not read ``placement.cp``,
``nn/_seams.py`` had no gather to build, and the only emitter of ``collectives.cp_gather`` anywhere
was the host ``OpTable`` arm the component tier replaced. So a dense model placed at ``cp=2``
SUCCEEDED -- and resolved BYTE-IDENTICALLY to the same model at ``cp=1``, because every op id, impl
id and recorded input was a function of the weights and the arch and none of them was a function of
which tokens the rank held. A context-parallel trainer would have handshaken clean against a non-CP
peer and then disagreed about numbers neither side could trace. The tier refused the placement
instead, which was the only safe answer while the port was unwritten.

WHAT IS TRUE NOW

The port is written. ``Seams.cp_attention`` installs ``make_cp_attention_core`` around the resolved
core and records the gather beside it under its own op id, so a cp=2 site resolves
``collectives.cp_gather:all_gather_unzigzag_fwd_sum_rs_bwd`` with ``{"cp": 2}`` where a cp=1 site
records the ``none`` sentinel. The CORE's own record does not move, and that is the claim: the
arithmetic is the same kernel over the same bytes, and what the cut changes is which rank held them.

Two shapes of statement live on :attr:`~isoexec.nn.Component.CONTEXT_PARALLEL`, and both are
statements rather than waivers. ``Attention`` states a SEAM. The token-wise kinds -- ``MLP``,
``RMSNorm``, ``Embedding``, ``LMHead``, ``DecoderBlock`` -- state that every op they run is a
function of ONE token's row, so a cut that changes which rows a rank holds changes nothing about
what it computes for them, and there is nothing for a seam to carry. ``GDN``, ``MoE`` and
``LatentAttention`` state NONE, each for its own arithmetic, and those refusals are the ones this
file keeps: they are the same admission ``runtimes/parallel.py::_refuse_component_context_parallel``
states over a whole tree and the incumbent's ``_refuse_context_parallel_rows`` states over a config.

WHAT THE DIGEST SEES, AND WHAT IT DELIBERATELY DOES NOT -- read this before changing a scope rule

``collectives.cp_gather`` is in ``checks/execution.py::PLACEMENT_SCOPED``, so the WHOLE-MODEL
execution digest is EQUAL at cp=1 and cp=2. That equality is now the POINT and not a hole, and the
difference from the old silence is which direction the implication runs. Before the seam, the
digests were equal and the BITS DIFFERED; with the seam, cp=2 and cp=1 evaluate the identical
attention row, so two peers that agree on the digest agree on the numbers -- which is the whole
definition of context parallelism here.

Scoping it out is also load-bearing rather than incidental. CP is a TRAINER-side layout of the token
stream: ``Placement`` admits cp=2 on a trainer with a live group and nowhere else, and
``checks/topology.py::_from_vllm`` refuses inference CP outright, so the engine a CP trainer
handshakes against never runs the op. Putting it in the shared digest would refuse every engine in
the fleet the moment a trainer turned CP on -- which is precisely the four ADMITTED rows
(T06: cp=2 alone; C7: PP=2 x CP=2; C6: TP=2 + SP x CP=2) and QUALIFYING composite C8. The incumbent
states the same thing in its own words: ``runtimes/tests/test_context_parallel_table_cpu.py`` asserts
"the digest must not move" and that ``execution_digest(sharded) == execution_digest(table)`` at cp=2.

So the difference is carried by the two things that CAN carry it: the RESOLUTION, which names the
gather at every attention site, and the cp DEGREE, which ``checks/topology.py`` judges per side
against the admitted envelope. :func:`test_the_record_comparison_is_sensitive_to_the_cut_now` is the
first of those, and it is the assertion a reader should look at if the seam ever goes missing again.

NON-VACUITY

The same test carries the old file's witness, inverted. It used to place one component twice under
two different cp degrees' worth of placement and show that every resolved op was IDENTICAL, which is
what made the silence undetectable. It now shows a CONTROL pair (cp=1 twice) that is still identical
beside a cut pair (cp=1 against cp=2) that differs at exactly one slot -- so the comparison is known
to be capable of reporting "equal", and the difference it reports is not an artifact of the method.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from isoexec.nn import Attention, Component, LatentAttention, PlacementError, place, resolved_ops
from isoexec.ops.table import OpTable
from isoexec.schema import Axis, Placement

from . import _fixtures as F
from . import _gdn_fixtures as GF
from . import _moe_fixtures as MF

GROUP = object()

#: What ``ops/collectives/spec.py`` declares for the trainer's qualified two-rank layout, and what
#: ``ops/collectives/cp_gather.py`` stamps on the core it returns. Read from the declaration rather
#: than spelled twice: an impl id this file invented would not be refused by the registry, it would
#: reach the digest as a per-op difference against the peer.
CP_OP = "collectives.cp_gather"
CP_IMPL = "all_gather_unzigzag_fwd_sum_rs_bwd"
NO_MOVEMENT = "none"


def placement(cp: int, *, tp: int = 1, side: str = "trainer") -> Placement:
    """A ``Placement`` at the CP degree under test. ``Placement`` itself requires a trainer side and
    a live group for cp>1, so those are not what this file is testing."""
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, 0, GROUP if tp > 1 else None)
    return Placement(
        tp=tp_axis,
        ep=one,
        dp=one,
        pp=one,
        etp=tp_axis if tp > 1 else one,
        cp=Axis(cp, 0, GROUP if cp > 1 else None),
        side=side,
        leaves=8,
    )


def _placed_attention(cp: int, *, side: str = "trainer") -> Attention:
    module = F.component(F.spec())
    place(module, placement(cp, side=side), prefix=F.SITE, op_table=OpTable(mode="reference"))
    return module


def _record(module) -> dict[str, tuple]:
    """``{slot: (op, impl, sorted inputs)}`` -- the three things ``checks/execution.py`` folds."""
    return {
        slot: (r.op, r.impl, tuple(sorted((k, repr(v)) for k, v in r.inputs.items())))
        for slot, r in resolved_ops(module)[F.SITE].items()
    }


# -- the kind that HAS a form ----------------------------------------------------------------------


def test_attention_is_placed_at_cp_two_and_installs_the_gather():
    """The conversion of this file's first assertion: what used to refuse is what now runs.

    Three statements, because the seam is three statements: the kind declares the form, the slot
    records the movement with the one input the caller chooses, and the CORE that performs it is
    the wrapped one -- which it says itself, through the ``cp_layout`` name
    ``ops/collectives/spec.py::CP_LAYOUT`` stamps on it.
    """
    assert Attention.CONTEXT_PARALLEL is not None
    attn = _placed_attention(cp=2)
    gather = attn.slots.resolved()["cp_gather"]
    assert (gather.op, gather.impl) == (CP_OP, CP_IMPL)
    assert dict(gather.inputs) == {"cp": 2}, "only the degree is the caller's; the layout is the impl's"
    assert gather.version == 1 and gather.provider == "ops.collectives"
    core = attn.slots.resolved()["core"]
    assert core.fn.cp_layout == "gather_full_keep_owned"
    # The callable that PERFORMS the gather says so, and it agrees with the slot that owns the
    # record -- which is what ``checks/execution.records_from_tree`` cross-checks rather than
    # emitting a second, input-less record for one movement.
    assert core.owns[CP_OP] == CP_IMPL and core.owns[core.op] == core.impl


def test_the_attention_core_s_own_resolution_does_not_move_across_the_cut():
    """What CP changes is which rank held the bytes, never which kernel reads them.

    If this ever fails, the seam has started selecting arithmetic, and the cp=2 trainer is no longer
    comparable to the cp=1 engine it is qualified against.
    """
    one, two = _placed_attention(cp=1), _placed_attention(cp=2)
    a, b = one.slots.resolved()["core"], two.slots.resolved()["core"]
    assert (a.op, a.impl, a.version, a.provider, dict(a.inputs)) == (b.op, b.impl, b.version, b.provider, dict(b.inputs))
    assert a.fn is not b.fn, "the cp=2 core is the wrapped one, or nothing gathers"


def test_an_engine_side_placement_records_the_identity_and_waits_for_its_core():
    """The side that never runs the seam still FILLS the slot, because an absent entry and a
    recorded 'no movement here' read the same to a human and differently to a peer."""
    engine = _placed_attention(cp=1, side="engine")
    assert engine.slots.resolved()["cp_gather"].impl == NO_MOVEMENT
    assert "core" in engine.slots.unfilled()


# -- the kinds that have NONE ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["gdn", "moe"])
def test_a_kind_that_states_no_form_still_refuses_a_context_parallel_placement_by_name(kind):
    """The half of this file that does not convert, and must not.

    A CP cut severs GDN's token-to-token recurrence and its conv halo, and a mixture routes PER
    TOKEN and dispatches over a group that knows nothing of the cut. Neither has a battery behind
    it, so neither states a form, and a model holding one of those rows refuses at placement -- by
    site, with the kind's own sentence, and with what to do instead.
    """
    module = {"gdn": GF.component(GF.spec()), "moe": MF.component(MF.spec())}[kind]
    with pytest.raises(PlacementError, match="context parallelism") as exc:
        place(module, placement(cp=2), prefix=F.SITE, op_table=OpTable(mode="reference"))
    message = str(exc.value)
    assert F.SITE in message, "a refusal at placement names the site the composition would run at"
    assert "cp=1" in message, "and says what to do instead"
    assert type(module).NO_CONTEXT_PARALLEL in message, "and says why THIS kind has none"


def test_the_absorbed_latent_row_states_no_form_either():
    """MLA is refused for what has been PROVED rather than for what could be written: the gather the
    fleet qualifies sits in front of ``attention.core.gqa``, and this kind's core is
    ``attention.core.mla``. ``runtimes/parallel.py::_refuse_component_context_parallel`` states the
    same admission over a tree ("only attention.core.gqa is wrapped")."""
    assert LatentAttention.CONTEXT_PARALLEL is None
    assert "attention.core.gqa" in LatentAttention.NO_CONTEXT_PARALLEL


def test_the_refusal_is_the_contract_s_and_not_each_kind_s_to_remember():
    """A novel component that states nothing about CP inherits the refusal rather than the silence.

    This is the whole shape of the fix, and it survives the port. The two kinds that DID refuse
    wrote the check into their own ``_place``; the kind that mattered did not, and nothing anywhere
    noticed. A rule every kind has to remember is the silence one kind forgets, so it lives on
    ``Component`` and the default is the closed one -- which is what makes the next kind, written
    after attention grew its seam, still fail closed.
    """

    class Novel(Component):
        SLOT_OPS: ClassVar[dict] = {"mm": "mm"}
        SLOTS = ("mm",)

        def facts(self):
            return {"kind": "novel"}

        def _place(self, placement):  # pragma: no cover - the refusal fires before this runs
            raise AssertionError("_place must not be reached at cp>1")

    assert Novel.CONTEXT_PARALLEL is None
    with pytest.raises(PlacementError, match="states no context-parallel form"):
        place(Novel(), placement(cp=2), prefix=F.SITE, op_table=OpTable(mode="reference"))


def test_a_kind_that_states_a_form_is_placed_rather_than_refused():
    """The declaration is a real door and not a comment: the refusal reads it, which is how the port
    that built the ``cp_gather`` seam turned it on by stating the form it built."""

    class WithForm(Component):
        SLOT_OPS: ClassVar[dict] = {}
        SLOTS: tuple = ()
        CONTEXT_PARALLEL = "gathers the full sequence and keeps this rank's rows"

        def facts(self):
            return {"kind": "with_form"}

        def _place(self, placement):
            self.saw_cp = placement.cp.size

    module = WithForm()
    place(module, placement(cp=2), prefix=F.SITE, op_table=OpTable(mode="reference"))
    assert module.saw_cp == 2


# -- what the resolution carries, and what the digest does with it ---------------------------------


def test_the_record_comparison_is_sensitive_to_the_cut_now():
    """THE witness this file exists for, in the two halves a witness needs.

    The CONTROL is what every pair used to look like: two placements differing in nothing resolve to
    the same op ids, impl ids and inputs at every slot. It is what made the old silence
    undetectable, and it is still true, so the comparison is known to be capable of reporting
    "equal" rather than reporting a difference for any two objects handed to it.

    The CUT is the conversion. Two placements differing ONLY in the CP degree now differ at exactly
    ONE slot -- the gather -- and the degree itself now reaches the record, which is the literal
    inversion of the assertion this file used to close with (``"cp" not in ...``). If a future
    change makes the seam vanish from the resolution, ``differing`` goes empty and this fails.
    """
    control_a, control_b = _record(_placed_attention(cp=1)), _record(_placed_attention(cp=1))
    assert control_a == control_b

    cut = _record(_placed_attention(cp=2))
    differing = {slot for slot in control_a if control_a[slot] != cut[slot]}
    assert differing == {"cp_gather"}, f"the cut must reach the record, and only at the seam: {differing}"
    assert cut["cp_gather"][:2] == (CP_OP, CP_IMPL)
    assert control_a["cp_gather"][:2] == (CP_OP, NO_MOVEMENT)
    # ...and the CP degree is in the record now, where it was in nothing at all before.
    assert "cp" in {key for record in cut.values() for key, _ in record[2]}


def test_the_whole_model_digest_folds_equal_across_the_cut_and_that_is_the_claim():
    """The scope rule, asserted where a reader of the seam is standing. See this module's header.

    This is NOT the old silence restated. Before the seam, the digests were equal and the BITS
    DIFFERED; with the seam, cp=2 and cp=1 evaluate the identical attention row, so the equality is
    what the two peers are entitled to rely on. The op is scoped out on BOTH sides for the same
    reason the sequence-parallel seams are -- it is a trainer-side layout, the engine never runs
    one, and an op in the shared digest would refuse every engine in the fleet the moment a trainer
    turned CP on. The pin on ``PLACEMENT_SCOPED`` is here so that a change to that rule fails beside
    the sentence explaining why it is what it is.
    """
    from isoexec.checks.execution import PLACEMENT_SCOPED, execution_view, records_from_tree
    from isoexec.core.registry_build import build_registry

    assert CP_OP in PLACEMENT_SCOPED
    registry = build_registry()
    one, two = records_from_tree(_placed_attention(cp=1)), records_from_tree(_placed_attention(cp=2))
    # The RECORDS differ -- that is the test above -- and the folded view does not.
    assert {(r.op, r.impl) for r in one} != {(r.op, r.impl) for r in two}
    assert CP_IMPL in {r.impl for r in two}
    assert execution_view(one, registry) == execution_view(two, registry)
    assert CP_OP not in execution_view(two, registry)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
