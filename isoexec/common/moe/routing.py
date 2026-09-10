"""The routing function of a mixture row (design 03 section 1.3).

    route(logits fp32 [T, E], spec: Mlp, *, want_scores_full: bool = True) -> RoutingResult
        RoutingResult(indices int32 [T, k], probs fp32 [T, k], scores_full fp32 [T, E] | None)

``logits`` is what the ``moe.route_score`` region produced: the fp32 ROUTER LOGITS (the softmax is
applied over the selected set here). Family contract constants, never fields: scores fp32; tie-break
``(score desc, index asc)``, stable, sorted; ``probs`` summing to one over the selected set.

``softmax_renorm`` is the only routing this tree implements, and ``Mlp.routing`` is the string that
names it. The v3 schema carried a ``RoutingKind`` enum with five members and a ``RouterSpec`` with
seven fields (group top-k, an expert bias, a scaling factor, a renormalize flag); four members had
no implementation, and of the fields only ``num_experts`` and ``top_k`` were ever read by a shipped
model. A second routing arrives with its own function and its own gate, not with a field.

Rounding schedule (pinned; this is what the production trainer AND engine run, and it is what HF's
``softmax -> topk -> renormalize`` equals algebraically): ``top-k over the fp32 logits`` then
``softmax over the k selected logits``, computed as the batch-invariant row decomposition
``m = max; e = exp(x - m); p = e / sum(e)``. ``scores_full`` (aux only) is the full softmax by the
same decomposition, materialized only when asked.

Stable tie-break: ``torch.topk`` does not promise a tie order. ``stable_topk`` implements
``(score desc, index asc)`` exactly with a stable descending sort.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``moe.route_mechanics:sigmoid_noaux_bias_select``
    megatron topk_routing_with_score_function's selection half, score_function='sigmoid' + expert_bias branch,
    deterministic-algorithms dense build. ONE impl at all four sites -- no site asymmetry, so no equivalence
    proof owed. The n_group=1 / topk_group=1 config is normalized to group_topk=None by
    runtimes/megatron/mla_spec.force_glm47_flash_provider: with a single group group_limited_topk masks nothing
    (masked_scores is a value-identical copy) and runs the same torch.topk, so the bypass is bitwise-identical
    and drops a view/topk/sum/masked_fill chain per layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ...schema import Mlp


@dataclass(frozen=True)
class RoutingResult:
    """What every routing function returns. A runtime value, not config: it is the output of the
    ``moe.route_mechanics`` region and it travels from there to ``moe.expert_mlp``."""

    indices: torch.Tensor  # [T, k] int32
    probs: torch.Tensor  # [T, k] fp32
    scores_full: torch.Tensor | None  # [T, E] fp32; collected only when the binding requests aux


def stable_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k over the last dim with the pinned tie-break (score desc, index asc). Returns
    (values fp32 [T,k], indices int32 [T,k]) in descending-score order."""
    if scores.dtype != torch.float32:
        raise TypeError(f"routing scores must be fp32, got {scores.dtype}")
    order = torch.sort(scores, dim=-1, descending=True, stable=True)
    idx = order.indices[..., :k]
    return order.values[..., :k].contiguous(), idx.to(torch.int32).contiguous()


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    """fp32 softmax over the last dim as the batch-invariant decomposition (amax, exp, sum, div)."""
    if x.dtype != torch.float32:
        raise TypeError(f"softmax input must be fp32, got {x.dtype}")
    m = torch.amax(x, dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return e / torch.sum(e, dim=-1, keepdim=True)


def softmax_renorm(logits: torch.Tensor, spec: Mlp, *, want_scores_full: bool = True) -> RoutingResult:
    """``softmax_renorm``: top-k on the fp32 logits, softmax over the selected."""
    if spec.routing != "softmax_renorm":
        raise ValueError(f"softmax_renorm called for routing {spec.routing!r}")
    vals, idx = stable_topk(logits, spec.top_k)
    probs = softmax_rows(vals)
    full = softmax_rows(logits) if want_scores_full else None
    return RoutingResult(indices=idx, probs=probs.contiguous(), scores_full=full)


def sigmoid_noaux_bias_select(logits: torch.Tensor, spec: Mlp, want_scores_full: bool = True, *, expert_bias):
    """Select using sigmoid scores plus correction bias; weight using unbiased scores.

GLM's single expert group needs no group masking. The correction bias influences
only selection, so it never receives a gradient. Selected weights renormalize
before the checkpoint's routed scale is applied.
"""
    if spec.routing != "sigmoid_noaux_bias_select" or logits.dtype != torch.float32:
        raise ValueError("sigmoid/noaux routing requires its declared spec and fp32 logits")
    if expert_bias.shape != (spec.num_experts,) or expert_bias.dtype != torch.float32:
        raise ValueError("expert correction bias must be fp32 [num_experts]")
    scores = torch.sigmoid(logits)
    _, idx = stable_topk(scores + expert_bias, spec.top_k)
    selected = torch.gather(scores, -1, idx.long())
    probs = selected / (selected.sum(-1, keepdim=True) + 1e-20)
    return RoutingResult(idx, (probs * spec.routed_scale).contiguous(), scores if want_scores_full else None)


ROUTING_FUNCTIONS: dict[str, Callable[..., RoutingResult]] = {
    "softmax_renorm": softmax_renorm,
    "sigmoid_noaux_bias_select": sigmoid_noaux_bias_select,
}

#: routing name -> the score fn applied to the fp32 router logits BEFORE the mechanics. Identity for
#: the softmax family: its softmax lives in the mechanics, over the selected set.
SCORE_FUNCTIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "softmax_renorm": lambda logits: logits,
    "sigmoid_noaux_bias_select": lambda logits: logits,
}


def route(logits_fp32: torch.Tensor, spec: Mlp, *, expert_bias: torch.Tensor | None = None) -> RoutingResult:
    """Reference composition score-fn -> mechanics for one row's routing (plain torch)."""
    score_fn, mech = SCORE_FUNCTIONS[spec.routing], ROUTING_FUNCTIONS[spec.routing]
    if logits_fp32.dtype != torch.float32:
        raise TypeError("router logits must be fp32")
    if spec.routing == "sigmoid_noaux_bias_select":
        if expert_bias is None:
            raise ValueError("sigmoid/noaux routing requires the checkpoint correction bias")
        return mech(score_fn(logits_fp32), spec, expert_bias=expert_bias)
    if expert_bias is not None:
        raise ValueError("softmax_renorm does not consume a correction bias")
    return mech(score_fn(logits_fp32), spec)


__all__ = [
    "RoutingResult",
    "stable_topk",
    "softmax_rows",
    "softmax_renorm",
    "ROUTING_FUNCTIONS",
    "SCORE_FUNCTIONS",
    "route",
]
