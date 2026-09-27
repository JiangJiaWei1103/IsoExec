"""What ``nn.MoE`` installs at each placement, and what its records may never be able to say.

The forward-parity and inventory proofs run at TP=1, where a mixture needs no movement at all. This
file is about the other degrees: which seam each slot records, what a recorded "no movement here"
looks like, and -- the ones that matter most -- the two records that used to be able to lie.

A NEGATIVE CONTROL leads the file. Everything else here asserts that the right thing is recorded;
:func:`test_the_reference_combine_at_ep_two_cannot_digest_equal_to_an_sm90_peer` asserts that the
wrong thing CANNOT be, which is the only shape of test that can guard a system whose whole value is
that a recorded fact is not able to be untrue. It is written against the digest rather than against
the impl id, because the impl id is an intermediate and the digest is what a handshake compares.

The owner-combine cases are gone with the machinery (``moe.py``, "the one layout this component
will not build"). They asserted the behaviour of a reduction layout that no production path could
reach and that the digest could not distinguish from the one it replaced.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.checks.execution import Record, per_op_digests, records_from_tree
from isoexec.nn import SeamError, Seams
from isoexec.nn._slots import BoundOp
from isoexec.nn.component import PlacementError
from isoexec.ops import table as _resolve
from isoexec.ops.collectives.spec import SP_SEAM_VERSION
from isoexec.ops.table import OpTable

from . import _moe_fixtures as F

#: The impl id a seam records where the placement asks for no movement at all.
NONE = "none"


def _double(monkeypatch) -> None:
    """Stand in for the bindings a host whose kernels expose the TP>1 seams would install.

    The plain-torch references state the ARITHMETIC of each op id and not the wiring: neither
    ``ref_shared_expert`` nor ``ref_expert_mlp`` takes a seam keyword, so a mixture cannot be placed
    at TP>1 over them at all. Each double wraps the real reference callable and adds only the seam,
    so what runs is still the reference's arithmetic and what changes is the wiring question the
    component asks -- does this binding expose the wire? The substitution goes through the ONE
    resolution point the component uses, and shows up in the identity report as a substitution.
    """
    real = _resolve.OpTable.bind

    def fake(self, op, *, site, inputs=None, convention=None, facts=None):
        r = real(self, op, site=site, inputs=inputs, convention=convention, facts=facts)
        if op == "moe.expert_mlp":

            def experts(x, routing, gate_up, down, *, n_leaves=None):
                return r.fn(x, routing, gate_up, down)

            return BoundOp(r.op, "double.experts", None, "test", r.inputs, experts)
        if op == "moe.shared_expert":

            def shared(x, gate, up, down, expert_gate, *, row_parallel=None, tp_copy=None):
                return r.fn(x, gate, up, down, expert_gate)

            return BoundOp(r.op, "double.shared", None, "test", r.inputs, shared)
        return r

    monkeypatch.setattr(_resolve.OpTable, "bind", fake)


def _placed(*, tp=1, ep=1, sp=False, shared=True, leaves=8, side="trainer"):
    moe = F.component(F.spec(shared_intermediate=F.SHARED_INTERMEDIATE if shared else 0))
    moe.apply_placement(F.placement(tp=tp, ep=ep, sp=sp, leaves=leaves, side=side), site=F.SITE, op_table=OpTable(mode="reference"))
    return moe


# -- the negative control ---------------------------------------------------------------------------


def _combine(records):
    return next(r for r in records if r.op == "moe.combine")


def test_the_reference_combine_at_ep_two_cannot_digest_equal_to_an_sm90_peer():
    """The comparison a reference must always lose, at the one placement where it used to win.

    ``_install_expert_parallel`` re-recorded the EP combine under the LITERAL
    ``pik_leaf_tree_ep_owner_fold`` whatever it had wrapped. On a non-accelerator host the base is
    ``ref.k_order_combine``, so the record became ``(moe.combine, pik_leaf_tree_ep_owner_fold,
    ops.reference)`` -- and that pair IS declared, with twin class ``moe.combine.korder_fp32``, so
    the fold handed a plain-torch fold the SM90 kernel's twin class and the two digested byte-equal.
    A CPU trainer at EP=2 handshook clean against an SM90 engine while running a torch k-order fold
    against a pik leaf-tree kernel.

    Both SM90 spellings are checked, because the fix must not merely move which one collides: the
    kernel's EP form and its base share one twin class, so a reference that recorded EITHER id
    would be in that class.
    """
    reference = _combine(records_from_tree(_placed(ep=2, shared=False)))
    assert reference.provider == _resolve.REFERENCE_PROVIDER
    mine = per_op_digests([reference])["moe.combine"]
    for impl in ("pik_leaf_tree_ep_owner_fold", "pik_leaf_tree"):
        peer = Record(reference.site, "moe.combine", impl, 1, "ops.moe", dict(reference.inputs))
        assert mine != per_op_digests([peer])["moe.combine"], (
            f"a reference composition digests equal to an sm90 peer's {impl}"
        )


def test_the_reference_experts_at_ep_two_cannot_digest_equal_to_an_sm90_peer():
    """The same control for the other EP-wrapped stage. It was already correct -- the id was derived
    from the base rather than spelled -- and it is pinned so that the two stages cannot part again.
    """
    records = records_from_tree(_placed(ep=2, shared=False))
    reference = next(r for r in records if r.op == "moe.expert_mlp")
    mine = per_op_digests([reference])["moe.expert_mlp"]
    for impl in ("cuda_wgmma_v1_ep_owner_a2a", "cuda_wgmma_v1"):
        peer = Record(reference.site, "moe.expert_mlp", impl, 1, "ops.moe", dict(reference.inputs))
        assert mine != per_op_digests([peer])["moe.expert_mlp"]


# -- what the EP wrappers record --------------------------------------------------------------------


def test_the_ep_wrappers_keep_the_resolved_impl_id_and_record_the_movement():
    """ONE doctrine for both stages: the id is read off what was resolved, the movement is an input.

    This is what ``Embedding`` does for the vocab-parallel gather-and-select, and it is the only
    doctrine under which a reference stays a reference: an id assembled by this tier -- a literal,
    or a concatenation onto the base -- is a name nothing read off a selected package, and the
    literal was how a plain-torch fold acquired a kernel's twin class.
    """
    moe = _placed(ep=2, shared=False)
    base = {op: _resolve.OpTable(mode="reference").bind(op, site=F.SITE, inputs={}).impl for op in ("moe.expert_mlp", "moe.combine")}
    experts, combine = moe.slots.resolved()["expert_mlp"], moe.slots.resolved()["combine"]
    assert (experts.impl, combine.impl) == (base["moe.expert_mlp"], base["moe.combine"])
    assert experts.inputs["ep"] == combine.inputs["ep"] == 2
    assert (experts.inputs["ep_movement"], combine.inputs["ep_movement"]) == ("owner_a2a", "owner_fold")


# -- sequence parallelism -------------------------------------------------------------------------


def test_the_sp_seams_are_installed_only_under_sequence_parallelism():
    """A mixture's router and shared expert read REPLICATED weights, so the block gathers the token
    stream in front of itself and scatters the result back.

    Run at ``ep=2``, which fixes ``etp=1``: the expert-tensor split is a separate seam with its own
    case below, and this one is about the token stream.
    """
    moe = _placed(tp=2, ep=2, sp=True, shared=False)
    gather, scatter = moe.slots.resolved()["sp_gather"], moe.slots.resolved()["sp_scatter"]
    assert (gather.op, gather.impl) == ("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd")
    assert (scatter.op, scatter.impl) == ("collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd")
    assert dict(gather.inputs) == {"tp": 2, "sp": True, "rank": 0}
    # READ OFF ``ops/collectives/spec.py``, which declares both seams at SP_SEAM_VERSION. A hard
    # ``None`` here understated what the registry knows: the version is the only declared signal
    # that a schedule changed, and a seam that answers None for one the registry versions is a
    # record that cannot report the change.
    assert gather.version == scatter.version == SP_SEAM_VERSION
    assert moe.slots.sp_gather.__name__ == "seq_all_gather_replicated_tp2"
    assert moe.slots.sp_scatter.__name__ == "seq_scatter_tp2"


@pytest.mark.parametrize(("tp", "ep"), [(1, 1), (2, 2)])
def test_without_sp_the_seams_record_no_movement_rather_than_nothing(tp, ep):
    """A recorded "no seam here" and an absent entry read the same to a human and differently to a
    peer comparison; only one of them is a statement."""
    moe = _placed(tp=tp, ep=ep, shared=False)
    assert {moe.slots.resolved()[s].impl for s in ("sp_gather", "sp_scatter")} == {NONE}
    assert moe.slots.sp_gather(torch.ones(2)).tolist() == [1.0, 1.0]  # the identity, callable


def test_the_fc1_gradient_wire_is_the_plain_tp_copy_even_under_sp(monkeypatch):
    """Under SP the MODULE-INPUT seam is the sequence gather, but the fc1 inside the block reads an
    ALREADY-gathered stream: gathering twice would duplicate tokens, while the per-rank partial
    input gradient still has to be summed by the fixed tree. So the two wires are different ops on
    the same placement, and the shared expert takes the second one."""
    _double(monkeypatch)
    moe = _placed(tp=2, sp=True)
    wire = moe.slots.resolved()["fc1_tp_copy"]
    assert (wire.op, wire.impl) == ("collectives.tp_copy", "identity_fwd_tree_sum_bwd")
    assert moe.slots.fc1_tp_copy.__name__ == "tp_copy_tp2"  # NOT seq_all_gather_tp2
    assert moe.slots.sp_gather.__name__ == "seq_all_gather_replicated_tp2"
    assert "tp_copy" in moe.slots.resolved()["shared_expert"].inputs["seams"]


def test_an_engine_wires_no_fc1_gradient_sum():
    assert _placed(tp=2, ep=2, shared=False, side="engine").slots.resolved()["fc1_tp_copy"].impl == NONE


# -- the shared expert's two wires ------------------------------------------------------------------


def test_at_tp_one_the_shared_expert_owns_its_own_fc2_and_the_slot_says_so():
    waiting = _placed().slots.unfilled()
    assert set(waiting) == {"shared_row_parallel"}
    assert "owns its whole fc2 contraction" in waiting["shared_row_parallel"].fill_verb


def test_a_row_with_no_shared_expert_says_nothing_fills_its_shared_slots():
    moe = _placed(shared=False)
    assert set(moe.slots.unfilled()) == {"shared_expert", "shared_row_parallel"}
    assert all("no shared expert" in u.fill_verb for u in moe.slots.unfilled().values())


def test_the_shared_expert_takes_both_wires_at_tp_above_one(monkeypatch):
    _double(monkeypatch)
    moe = _placed(tp=2)
    assert moe.slots.resolved()["shared_expert"].inputs["seams"] == ("row_parallel", "tp_copy")
    rp = moe.slots.resolved()["shared_row_parallel"]
    # The REFERENCE leaf tree, because this host serves no accelerator: see
    # ``test_a_sequence_parallel_reduce_scatter_has_no_plain_torch_statement`` for the other arm.
    assert (rp.op, rp.impl, rp.provider) == (
        "collectives.row_parallel", "ref.leaf_tree", _resolve.REFERENCE_PROVIDER,
    )


# -- the expert-tensor split --------------------------------------------------------------------------


def test_the_etp_tree_runs_inside_the_experts_and_records_the_split(monkeypatch):
    """Each rank reduces its fc2 partial with the fixed tree before the ordered fold.

    ``etp`` and ``fc2_leaves_local`` ride along and are NOT hashed against a declared impl, which is
    the leaf-tree contract speaking: the fold's result is a function of ``leaves`` and
    ``leaf_dtype`` -- both declared -- and not of how many ranks own them.
    """
    _double(monkeypatch)
    moe = _placed(tp=4, shared=False)
    experts = moe.slots.resolved()["expert_mlp"]
    assert (experts.inputs["etp"], experts.inputs["fc2_leaves_local"]) == (4, 2)  # leaves=8 over etp=4
    assert experts.inputs["seams"] == ("n_leaves",)
    assert "deferred" not in experts.inputs, "the owner layout is not built here; see moe.py"
    assert moe.slots.expert_mlp.__name__ == "expert_mlp_etp4"
    assert int(experts.inputs["leaves"]) == 8, "the GLOBAL leaf plan stays on the record"


def test_an_expert_leaf_plan_the_degree_does_not_divide_is_refused(monkeypatch):
    _double(monkeypatch)
    with pytest.raises(PlacementError, match="not divisible by etp="):
        _placed(tp=8, leaves=4, shared=False)


# -- the row-parallel seam on a host that cannot run the kernel ---------------------------------------


def test_a_sequence_parallel_reduce_scatter_has_no_plain_torch_statement():
    """The reduce-scatter branch used to be chosen ABOVE the arch question, so a non-accelerator
    host recorded ``pik_tree_rs`` -- a declared SM90 impl id, in the same twin class as
    ``pik_tree`` -- from a composition running plain torch. That is the false-equal the plain branch
    below spends thirty lines of docstring preventing, two branches later.

    There is no reference to fall back to, so it refuses. A refusal at placement names the
    composition; a fabricated id names the wrong kernel and then fails inside the arithmetic.
    """
    placement = F.placement(tp=2, sp=True)
    with pytest.raises(SeamError, match="no plain-torch statement"):
        Seams(placement, F.SITE, op_table=OpTable(mode="reference")).row_parallel()
    # Inside a region something already gathered, the same placement is the plain fixed tree, and
    # THAT has a reference. The mixture's shared expert is the shipped case.
    inside = Seams(placement, F.SITE, op_table=OpTable(mode="reference")).row_parallel(inside_sp_gather=True)
    assert (inside.impl, inside.provider) == ("ref.leaf_tree", _resolve.REFERENCE_PROVIDER)
