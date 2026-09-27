"""Verify that selected implementations with engagement counters served calls after installation.
Counter accessors are imported lazily so inspection remains CPU-safe.
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Mapping, Sequence

from isoexec.checks import Refusal


def _logprobs_sm90() -> dict:
    """Read adapter-level serve and decline counters for full-row and sampled logprob paths."""
    from isoexec.ops.logprobs import stats

    counts = stats()
    return {"served": counts["full_calls"] + counts["sampled_calls"], **counts}


def _router_o2() -> dict:
    from isoexec.ops.moe import engine_router_o2_counts

    return engine_router_o2_counts()


def _sm90_experts() -> dict:
    from isoexec.ops.moe import stats

    counts = stats()
    return {"served": counts["forward"], **counts}


def _pik_transport() -> dict:
    from isoexec.ops.collectives.pik_tp_invariant import pik_transport_status

    status = pik_transport_status()
    # `transport_counts` reports per-transport call counts; any of them is a serve, and which one
    # ran is latency, not bits (the tree is the same tree). "state" is a label, not a count.
    served = sum(v for k, v in status.items() if k != "state" and isinstance(v, int))
    return {"served": served, "transport": status.get("state"), "detail": status}


def _gdn_core() -> dict:
    """Combine trainer-entry and engine-state counters; the BV=64 relaunch counter alone does not
    cover every geometry.
    """
    from isoexec.ops.gdn import fused_rows_census
    from isoexec.ops.gdn import fused_split_census
    from isoexec.ops.gdn import native_core_census
    from isoexec.ops.gdn import native_cpr_entry_census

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
    from isoexec.ops.mm.mm_cublaslt import cublaslt_census

    return cublaslt_census()


# ``(op_id, impl_id) -> () -> {"served": int, ...}``. The impls that can silently decline.
CENSUS: Mapping[tuple[str, str], Callable[[], dict]] = {
    ("logprobs.log_softmax", "sm90_online_leaf8_v1"): _logprobs_sm90,
    ("moe.route_mechanics", "fused_o2"): _router_o2,
    ("moe.expert_mlp", "cuda_wgmma_v1"): _sm90_experts,
    ("moe.expert_mlp", "cuda_wgmma_v1_ep_owner_a2a"): _sm90_experts,
    ("collectives.tree_all_reduce", "pik_tree"): _pik_transport,
    ("gdn.core", "native_fused_sigmoid"): _gdn_core,
    ("gdn.core", "cuda_recurrence_v1"): _gdn_core,
    ("mm", "cublaslt_pinned"): _cublaslt,
}


# Missing counters: moe.combine:pik_leaf_tree and collectives.row_parallel:pik_tree.
# Owner-exchange counts do not measure the combine fold; both arithmetic kernels also run at
# TP=1.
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

# Tree all-reduce requires serves only above TP=1. Row-parallel leaf reductions run at TP=1 and
# must not receive this exemption.
TOPOLOGY_CONDITIONAL: Mapping[tuple[str, str], str] = {
    ("collectives.tree_all_reduce", "pik_tree"): "tp",
}


def owes_engagement(
    op_id: str,
    impl_id: str,
    degrees: Mapping[str, int] | None,
    reached: Collection[str] | None = None,
) -> bool:
    """Require engagement only for reached operations whose topology-conditional communication axis
    exceeds one.
    """
    if reached is not None and op_id not in reached:
        return False
    axis = TOPOLOGY_CONDITIONAL.get((op_id, impl_id))
    if axis is None:
        return True
    if degrees is None:
        return True
    return int(degrees.get(axis, 1)) > 1


def bound_impls(source: Sequence[Any]) -> list[tuple[str, str]]:
    """Read local callable identities; fused sub-ops are witnessed by their owner."""
    return [(record.op, record.impl) for record in source if not record.owned]


def engagement(source: Sequence[Any]) -> dict[str, dict]:
    """``{"op:impl": counts}`` for every bound impl this composition has a census for."""
    out: dict[str, dict] = {}
    for op_id, impl_id in bound_impls(source):
        probe = CENSUS.get((op_id, impl_id))
        if probe is not None:
            out[f"{op_id}:{impl_id}"] = probe()
    return out


def baseline(source: Sequence[Any]) -> dict[str, int]:
    """Capture install-time counters so installation probes cannot satisfy the first-forward
    engagement check.
    """
    return {key: int(value.get("served", 0)) for key, value in engagement(source).items()}


def check_engagement(
    source: Sequence[Any],
    *,
    side: str,
    since: Mapping[str, int] | None = None,
    degrees: Mapping[str, int] | None = None,
    reached: Collection[str] | None = None,
) -> dict[str, dict]:
    """Require new serves since the install baseline and return the measured census. Without a
    baseline, compare against zero.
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
