"""Verify that selected implementations with engagement counters served calls after installation.
Counter accessors are imported lazily so inspection remains CPU-safe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Sequence, cast

from isoexec.checks import Refusal

if TYPE_CHECKING:
    from torch import nn


def _logprobs_sm90() -> dict:
    """Read adapter-level serve and decline counters for full-row and sampled logprob paths."""
    from isoexec.ops.logprobs import stats

    counts = cast(Callable[[], dict[str, int]], stats)()
    return {"served": counts["full_calls"] + counts["sampled_calls"], **counts}


def _router_o2() -> dict:
    from isoexec.ops.moe import engine_router_o2_counts

    return cast(Callable[[], dict[str, int]], engine_router_o2_counts)()


def _sm90_experts() -> dict:
    from isoexec.ops.moe import stats

    counts = cast(Callable[[], dict[str, int]], stats)()
    return {"served": counts["forward"] - counts.get("after_fc2_forward", 0), **counts}


def _sm90_experts_after_fc2() -> dict:
    from isoexec.ops.moe import stats

    counts = cast(Callable[[], dict[str, int]], stats)()
    return {"served": counts["after_fc2_forward"], **counts}


def _sm100_experts_after_fc2() -> dict:
    from isoexec.ops.moe.moe_sm100.integration import stats

    counts = stats()
    return {"served": counts["after_fc2_forward"], **counts}


def _cublaslt() -> dict:
    from isoexec.ops.mm.mm_cublaslt import cublaslt_census

    return cublaslt_census()


def _gdn_cpr_core() -> dict:
    """Count this implementation's launch submissions, including CUDA graph capture."""
    from isoexec.ops.gdn import IMPL, ops

    if IMPL != "cuda_cpr_v1":
        raise RuntimeError(f"cuda_cpr_v1 engagement requested while selected GDN core is {IMPL}")
    return ops.census()


# ``(op_id, impl_id) -> () -> {"served": int, ...}``. The impls that can silently decline.
CENSUS: Mapping[tuple[str, str], Callable[[], dict]] = {
    ("logprobs.log_softmax", "sm90_online_leaf8_v1"): _logprobs_sm90,
    ("moe.route_mechanics", "fused_o2"): _router_o2,
    ("moe.expert_mlp", "cuda_wgmma_v1"): _sm90_experts,
    ("moe.expert_mlp", "cuda_wgmma_after_fc2_v1"): _sm90_experts_after_fc2,
    ("moe.expert_mlp", "sm100_tcgen05_after_fc2_v1"): _sm100_experts_after_fc2,
    ("gdn.core", "cuda_cpr_v1"): _gdn_cpr_core,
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
        "served counter for it; transport counts measure communication, not the local reduction"
    ),
}


def owes_engagement(
    op_id: str,
    impl_id: str,
    degrees: Mapping[str, int] | None,
    reached: Collection[str] | None = None,
) -> bool:
    """Require engagement for reached operations; current kernels also run at degree one."""
    del impl_id, degrees
    return reached is None or op_id in reached


def bound_impls(source: Sequence[Any] | nn.Module) -> list[tuple[str, str]]:
    """Read records or placed component bindings; fused sub-ops use their owner."""
    from torch import nn

    from isoexec.checks.execution import records_from_tree

    records = records_from_tree(source) if isinstance(source, nn.Module) else source
    return [(record.op, record.impl) for record in records if not record.owned]


def engagement(source: Sequence[Any] | nn.Module) -> dict[str, dict]:
    """``{"op:impl": counts}`` for every bound impl this composition has a census for."""
    out: dict[str, dict] = {}
    for op_id, impl_id in bound_impls(source):
        probe = CENSUS.get((op_id, impl_id))
        if probe is not None:
            out[f"{op_id}:{impl_id}"] = probe()
    return out


def baseline(source: Sequence[Any] | nn.Module) -> dict[str, int]:
    """Capture install-time counters so installation probes cannot satisfy the first-forward
    engagement check.
    """
    return {key: int(value.get("served", 0)) for key, value in engagement(source).items()}


def check_engagement(
    source: Sequence[Any] | nn.Module,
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
    "baseline",
    "bound_impls",
    "check_engagement",
    "engagement",
    "owes_engagement",
]
