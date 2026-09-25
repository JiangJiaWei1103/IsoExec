"""Check 6 -- engagement: every selected impl that CAN silently decline actually served calls.

An impl id in the op table is a binding, never an execution. Eight of the shipped kernels choose at
call time whether to run: the fused MoE router and experts decline an unadmitted shape, the owner
combine falls back to in-place trees, rowinv declines a geometry it cannot prove, the pinned
cuBLASLt provider falls through to Triton on any layout it was not admitted for, the GDN fused paths
decline and take a slower one. Every one of those declines is legal *on its own side* -- the
fallback is a proven twin or a slower-but-equal path -- and every one of them is a split-brain
composition when it happens on ONE side only, behind a handshake that still matches.

So after the first real forward, each bound impl with a live census must report ``served > 0``.

This module holds the census table and nothing else. The counters live with their kernels, because
only the kernel knows what it decided; ``CENSUS`` maps ``(op_id, impl_id)`` to the accessor and is
the list of impls whose engagement is CHECKABLE. An impl absent from the table cannot decline (or
has no counter yet) and owes nothing -- which is a statement about the kernel, not a waiver.

Imports are lazy and per entry: a trainer process must not import the engine's kernels to ask
whether its own rowinv served, and a CPU test must be able to read the table without a GPU.
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Mapping, Sequence

from ..core.bindings import OpTable
from . import Refusal


def _logprobs_sm90() -> dict:
    """``logprobs.log_softmax:sm90_online_leaf8_v1``: the SM90 adapters count their own serves.

    The counters are the adapters' (``full_calls`` for the engine's full row, ``sampled_calls`` for the
    trainer's sampled/TP-shard path), not the kernel's, because the ADAPTER is what can decline: an
    unsupported vocabulary or layout returns ``None`` and the caller keeps the incumbent, which is
    exactly the silent one-sided composition change this check exists for. ``decline_reason`` rides
    along so a red verdict names the geometry it refused.
    """
    from ..ops.logprobs import stats

    counts = stats()
    return {"served": counts["full_calls"] + counts["sampled_calls"], **counts}


def _router_o2() -> dict:
    from ..ops.moe import engine_router_o2_counts

    return engine_router_o2_counts()


def _sm90_experts() -> dict:
    from ..ops.moe import stats

    counts = stats()
    return {"served": counts["forward"], **counts}


def _pik_transport() -> dict:
    from ..ops.collectives.pik_tp_invariant import pik_transport_status

    status = pik_transport_status()
    # `transport_counts` reports per-transport call counts; any of them is a serve, and which one
    # ran is latency, not bits (the tree is the same tree). "state" is a label, not a count.
    served = sum(v for k, v in status.items() if k != "state" and isinstance(v, int))
    return {"served": served, "transport": status.get("state"), "detail": status}


def _gdn_core() -> dict:
    """The GDN core's engagement, summed over the four counters that can witness it.

    The TRAINER's witness is ``native_cpr_entry`` -- the entry `runtimes/eager/host.gdn_core_native_cpr`
    calls, i.e. the binding itself. The ENGINE's is the cpr state machine, whose per-call work is the
    fused row kernel and the fused QKVAB split. ``native_core_bv64`` is summed too but is not a
    witness on its own: it counts a BV=64 RELAUNCH admitted only at K=V=128, so it reads 0 on the
    tiny model while the core runs on every layer -- which is what made check 6 refuse a green
    smoke_worker run before the entry counter existed.
    """
    from ..ops.gdn import fused_rows_census
    from ..ops.gdn import fused_split_census
    from ..ops.gdn import native_core_census
    from ..ops.gdn import native_cpr_entry_census

    parts = {
        "native_cpr_entry": native_cpr_entry_census(),
        "native_core_bv64": native_core_census(),
        "cpr_fused_rows": fused_rows_census(),
        "fused_split": fused_split_census(),
    }
    return {
        "served": sum(int(p.get("served", 0)) for p in parts.values()),
        "detail": parts,
    }


def _cublaslt() -> dict:
    from ..ops.mm.mm_cublaslt import cublaslt_census

    return cublaslt_census()


#: ``(op_id, impl_id) -> () -> {"served": int, ...}``. The impls that can silently decline.
CENSUS: Mapping[tuple[str, str], Callable[[], dict]] = {
    ("logprobs.log_softmax", "sm90_online_leaf8_v1"): _logprobs_sm90,
    ("moe.route_mechanics", "fused_o2"): _router_o2,
    ("moe.expert_mlp", "cuda_wgmma_v1"): _sm90_experts,
    ("moe.expert_mlp", "cuda_wgmma_v1_ep_owner_a2a"): _sm90_experts,
    ("collectives.tree_all_reduce", "pik_tree"): _pik_transport,
    ("gdn.core", "native_fused_sigmoid"): _gdn_core,
    # Same witnesses the sm90 engine was checked against before its impl id was corrected.
    ("gdn.core", "cuda_recurrence_v1"): _gdn_core,
    ("mm", "cublaslt_pinned"): _cublaslt,
}


#: NOT censused, and why -- the list matters as much as CENSUS does.
#:
#: ``moe.combine:pik_leaf_tree``. The plan named ``moe_pik_combine_owner.engine_owner_counts`` for
#: it. That accessor counts the OWNER EXCHANGE -- an optional TP>1 acceleration behind
#: ``ISOEXEC_MOE_PIK_OWNER_COMBINE`` (default off) in which each rank folds only its own
#: tokens and reads its peers over NVLink. The BINDING is the k-order fp32 fold, which runs on every
#: placement including TP=1, where the owner exchange does not exist at all. Wiring the two together
#: refused every single-GPU gate for a kernel that had run correctly (measured: gate_vllm_engine tiny and
#: endurance, 2026-09-07), and would still have passed a run in which the fold itself changed.
#: An instrument that answers a different question than the check asks is worse than none. Closing
#: this needs a ``served`` counter on the fold itself; until that exists the entry is absent, and
#: absent means "this impl owes nothing", which is a statement about the KERNEL's instrumentation and
#: not a waiver.
#:
#: ``collectives.row_parallel:pik_tree``. It ran on every forward at TP=1 and had no counter, so
#: check 6 could not have seen it decline; what it had instead was a :data:`TOPOLOGY_CONDITIONAL`
#: entry saying it owed nothing below TP=2, which was false. The entry is gone; the absence of a
#: census is now the honest statement of the same gap, and closing it needs a ``served`` counter on
#: ``pik.linear.row_parallel_linear``.
NOT_CENSUSED: Mapping[tuple[str, str], str] = {
    ("moe.combine", "pik_leaf_tree"): (
        "engine_owner_counts measures the owner EXCHANGE (TP>1, flag-gated), not the k-order fold "
        "this impl id names; the fold has no served counter yet"
    ),
    ("collectives.row_parallel", "pik_tree"): (
        "the leaf-tree GEMM runs on every forward at every TP, including 1, and pik exposes no "
        "served counter for it; _pik_transport counts the all-reduce, which is a different question"
    ),
}

#: Impls whose engagement is a function of the PLACEMENT rather than of the forward.
#:
#: ``collectives.tree_all_reduce:pik_tree`` is bound on every table, including a TP=1 one -- the
#: table describes the composition, and the composition includes "this is the reduction we would
#: use". At TP=1 there is no reduction to make and the kernel is never called, which is correct and
#: which check 6 read as a bound impl that never ran. A refusal that fires on every single-GPU gate
#: is a bug in the check, so the condition is stated: this entry owes calls only when its axis is
#: bigger than one. The map is deliberately tiny and per-entry -- "skip anything that looks like a
#: collective" would silently exempt a real TP>1 split-brain.
#:
#: ``collectives.row_parallel:pik_tree`` is NOT in the map and must not be. It was, on the reading
#: that a row-parallel binding at TP=1 has "no reduction to make" -- but the reduction it names is
#: the leaf tree, not the cross-rank fold, and the leaf-tree GEMM runs on every forward at TP=1
#: (``runtimes/eager/host.py::row_parallel_trainer``, ``tp_size=1``, G bf16 leaves folded in fp32).
#: The exemption therefore waived a real serve, and a ``row_parallel`` that never ran -- every
#: o_proj and fc2 silently on ``mm`` instead, a 41%-of-elements difference -- would have passed
#: check 6 on every single-GPU gate. Only the all-reduce is genuinely topology-conditional: at TP=1
#: there is nothing to reduce ACROSS and the kernel is never called.
TOPOLOGY_CONDITIONAL: Mapping[tuple[str, str], str] = {
    ("collectives.tree_all_reduce", "pik_tree"): "tp",
}


def owes_engagement(
    op_id: str,
    impl_id: str,
    degrees: Mapping[str, int] | None,
    reached: Collection[str] | None = None,
) -> bool:
    """Must this bound impl have served?

    Two ways the answer is no, and both are properties of the DEPLOYMENT rather than waivers:

    * the op is not REACHED by this config's census. A host's op table is the whole family's op
      set -- ``trainer_op_table(cfg)`` binds every id the family can reach -- while
      ``schema.region_ids_used(cfg)`` is the set some stage of THIS config actually resolves. The
      9B is dense, so its table carries ``moe.expert_mlp:fused`` and no stage ever calls it
      (measured: gate_vllm_engine 9B, 2026-09-07). This is the ``reached`` filter the deleted install
      fingerprint applied for exactly the same reason, and it is the one part of that machinery
      that was answering a real question.
    * the op is :data:`TOPOLOGY_CONDITIONAL` and its axis is 1 -- an ACROSS-rank reduction bound at
      TP=1 has nothing to reduce across and is never called. Read narrowly: an op whose arithmetic
      runs locally at TP=1 does not qualify however collective its name looks, which is what put
      ``collectives.row_parallel`` in the map by mistake.
    """
    if reached is not None and op_id not in reached:
        return False
    axis = TOPOLOGY_CONDITIONAL.get((op_id, impl_id))
    if axis is None:
        return True
    if degrees is None:
        return True
    return int(degrees.get(axis, 1)) > 1


def bound_impls(source: OpTable | Sequence[Any]) -> list[tuple[str, str]]:
    """``[(op id, impl id)]`` for the impls ``source`` BINDS, from either source of a composition.

    An ``OpTable`` states its bindings and this reads them in ``op_ids()`` order, exactly as this
    module always has. A record list -- what a walk of the placed component tree produces -- states
    one record per ``(site, op)`` pair, so the same pair recurs at every site that resolved it; the
    caller keys by ``"op:impl"`` and the repetition collapses.

    OWNED records are left out, and the omission matches the table: an owned op is an op some other
    record's callable also computes, and a table lists it under ``OpBinding.owns`` rather than as a
    binding of its own. The census asks "did the impl this process SELECTED serve calls", and the
    impl a fused stage folds in is witnessed by the owner's counter, not by one of its own.
    """
    if isinstance(source, OpTable):
        return [(op_id, source[op_id].impl_id) for op_id in source.op_ids()]
    return [(record.op, record.impl) for record in source if not record.owned]


def engagement(source: OpTable | Sequence[Any]) -> dict[str, dict]:
    """``{"op:impl": counts}`` for every bound impl this composition has a census for."""
    out: dict[str, dict] = {}
    for op_id, impl_id in bound_impls(source):
        probe = CENSUS.get((op_id, impl_id))
        if probe is not None:
            out[f"{op_id}:{impl_id}"] = probe()
    return out


def baseline(source: OpTable | Sequence[Any]) -> dict[str, int]:
    """``{"op:impl": served}`` at INSTALL time -- the floor a real forward must rise above.

    Absolute ``served > 0`` is not the right test and the field said so. ``install_mm_cublaslt``
    PROBES the pinned provider at install (the per-shape soundness census calls it on every admitted
    shape), so ``mm:cublaslt_pinned`` reports a healthy count in a process whose model has not run a
    single GEMM. Any counter a kernel increments during its own installation has the same shape.
    Snapshotting at install and requiring the count to have RISEN makes the check say what it means:
    this forward ran that kernel.
    """
    return {key: int(value.get("served", 0)) for key, value in engagement(source).items()}


def check_engagement(
    source: OpTable | Sequence[Any],
    *,
    side: str,
    since: Mapping[str, int] | None = None,
    degrees: Mapping[str, int] | None = None,
    reached: Collection[str] | None = None,
) -> dict[str, dict]:
    """After the first real forward: refuse any bound, censused impl that served no NEW calls.

    ``side`` is report material -- ``"trainer"`` or ``"engine"`` -- so the refusal says which process
    never ran the kernel it declared. ``since`` is the :func:`baseline` taken at install; without it
    the floor is zero, which is the weaker (install-probe-blind) form. Returns the census it judged,
    for the receipt.
    """
    floor = dict(since or {})
    counts = engagement(source)
    for key, value in sorted(counts.items()):
        op_id, _, impl_id = key.rpartition(":")
        if not owes_engagement(op_id, impl_id, degrees, reached):
            value["owed"] = False
            continue
        served = int(value.get("served", 0))
        was = int(floor.get(key, 0))
        if served <= was:
            raise Refusal(
                f"engagement.{key}: the {side} bound this impl and it served {served - was} calls since "
                f"install (census={value!r}, install floor {was}); a selected impl that never ran is the "
                f"other side running a different kernel behind a matching handshake"
            )
    return counts


__all__ = [
    "CENSUS",
    "NOT_CENSUSED",
    "TOPOLOGY_CONDITIONAL",
    "baseline",
    "bound_impls",
    "check_engagement",
    "engagement",
    "owes_engagement",
]
