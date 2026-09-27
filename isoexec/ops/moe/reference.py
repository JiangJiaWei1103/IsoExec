"""The plain-torch REFERENCE of the mixture family: router, mechanics, experts and combine.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/moe/eager.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what an explicit reference OpTable binds.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

Rounding schedules these op ids pin:

``moe.route_score``
    the fp32 router GEMM -- logits ``[T, E]``, weight held fp32, bf16 activations upcast exactly.
    The trainer's ``deterministic_fp32_gemm`` runs the same algebra through the installed
    ``aten::mm`` override, which is what keeps the router weights in the autograd graph and what
    makes the gating GEMM row-invariant (4.3e-5 row drift without it). ``sigmoid_fp32_gemm`` is
    ``sigmoid`` over that output; ``torch.sigmoid`` is bitwise prefix-invariant over T, so that half
    needs no fused twin.

``moe.route_mechanics``
    delegated to ``ops/moe/routing.py``'s :data:`ROUTING_FUNCTIONS` -- ``Mlp.routing`` names the
    function, and a second routing arrives with its own entry rather than with a field. The
    mechanics are already plain torch, so this reference IS the selection the trainer runs; what
    differs on an accelerator is the fused O2 kernel that absorbs it.

``moe.expert_mlp``
    per (token, slot): ``fc2(act(fc1(x)) * p)`` with bf16 GEMM boundaries and fp32 out, the routing
    probability applied PRE-fc2.

``moe.shared_expert``
    the shared SwiGLU MLP times ``sigmoid(shared_expert_gate(x))``. Elementwise apart from the
    mm-region GEMMs, so batch/prefix invariant by construction.

``moe.combine``
    fp32 k-order sum -- slot order IS descending-score order IS the routing's fixed order -- then
    the shared-expert add, with NO rounding. The bf16 round belongs to the residual seam.

The GEMM and the activation are imported from the families that state them rather than restated
here: one statement per op id, bound as many times as it runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...core.bindings import BoundOp
from ...schema import Mlp
from ..mlp.reference import ref_silu_mul
from ..mm.reference import ref_mm
from .carriers import ExpertOutputs, RoutingResult
from .routing import ROUTING_FUNCTIONS

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_route_score(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """The fp32 router GEMM: logits [T, E] (weight held fp32; bf16 activations upcast exactly)."""
    return x.to(torch.float32) @ router_w.to(torch.float32).t()


def ref_route_mechanics(scores: torch.Tensor, spec: Mlp, want_scores_full: bool = True, **kwargs) -> RoutingResult:
    return ROUTING_FUNCTIONS[spec.routing](scores, spec, want_scores_full=want_scores_full, **kwargs)


def ref_expert_mlp(x: torch.Tensor, routing: RoutingResult, gate_up: torch.Tensor, down: torch.Tensor) -> ExpertOutputs:
    """Per (token, slot): fc2(act(fc1(x)) * p) with bf16 GEMM boundaries, fp32 out (probs PRE-fc2)."""
    T, k = routing.indices.shape
    E, twoI, H = gate_up.shape
    I = twoI // 2  # noqa: E741
    rows = torch.zeros(T, k, H, dtype=torch.float32, device=x.device)
    for e in range(E):
        tok, slot = (routing.indices == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        xs = x[tok]
        gu = ref_mm(xs, gate_up[e])
        h = ref_silu_mul(gu[:, :I], gu[:, I:])
        h = (h.to(torch.float32) * routing.probs[tok, slot][:, None]).to(x.dtype)
        rows[tok, slot] = ref_mm(h, down[e]).to(torch.float32)
    return ExpertOutputs(rows=rows, layout="per_slot", routing=routing)


def ref_shared_expert(x, gate, up, down, expert_gate) -> torch.Tensor:
    h = ref_silu_mul(ref_mm(x, gate), ref_mm(x, up))
    y = ref_mm(h, down).to(torch.float32)
    if expert_gate is not None:
        g = torch.sigmoid(x.to(torch.float32) @ expert_gate.to(torch.float32).t())  # [T, 1]
        y = y * g
    return y


def ref_combine(routed: ExpertOutputs, shared: torch.Tensor | None) -> torch.Tensor:
    """fp32 k-order sum (slot order == descending-score order == the routing's fixed order), then
    the shared-expert add; NO rounding (the seam casts)."""
    if routed.layout == "combined":
        acc = routed.rows
    else:
        acc = routed.rows[:, 0, :].clone()
        for j in range(1, routed.rows.shape[1]):
            acc = acc + routed.rows[:, j, :]
    if shared is not None:
        acc = acc + shared.to(torch.float32)
    return acc


def bindings(plan: "ReferencePlan") -> dict[str, BoundOp]:
    """This family's contribution to ``ops/reference.py::reference_bindings``."""
    del plan
    return {
        "moe.route_score": BoundOp(
            "moe.route_score", "ref.router_gemm_fp32", None, "ops.reference", fn=ref_route_score
        ),
        "moe.route_mechanics": BoundOp(
            "moe.route_mechanics", "ref.stable_topk_softmax", None, "ops.reference", fn=ref_route_mechanics
        ),
        "moe.expert_mlp": BoundOp("moe.expert_mlp", "ref.experts", None, "ops.reference", fn=ref_expert_mlp),
        "moe.shared_expert": BoundOp("moe.shared_expert", "ref.shared", None, "ops.reference", fn=ref_shared_expert),
        "moe.combine": BoundOp("moe.combine", "ref.k_order_combine", None, "ops.reference", fn=ref_combine),
    }


__all__ = [
    "bindings",
    "ref_combine",
    "ref_expert_mlp",
    "ref_route_mechanics",
    "ref_route_score",
    "ref_shared_expert",
]
