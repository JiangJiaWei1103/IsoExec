"""Top-k mixture of experts with routed and shared expert outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from ...schema import Mlp as MlpSpec
from ...schema import ModelConfig, SequenceContext
from ..bindings import OpTable, identity, require
from ..vocabulary import moe_vocabulary, torch_dtype
from .routing import RoutingResult


@dataclass(eq=False)
class ExpertOutputs:
    """FP32 expert rows with an explicit routing, folded, or deferred-partial layout.
    The combined_local layout contains this SP rank's token rows only."""

    rows: torch.Tensor
    layout: str
    routing: RoutingResult
    extra: Any = None  # kernel-private (e.g. a permutation) -- opaque to the model
    reduce: Callable[[torch.Tensor], torch.Tensor] | None = None  # the deferred tree, iff layout == "permuted_partial"
    combine_rows: torch.Tensor | None = None  # explicit inverse permutation, [T,k] int32


@dataclass(eq=False)
class SharedExpertPartial:
    """Shared-expert partial whose fixed-tree reduction is deferred to the combine operation."""

    partial: torch.Tensor  # [T, H]
    gate: torch.Tensor | None  # [T, 1] bf16 = torch.sigmoid(F.linear(x, expert_gate)), already rounded; None if ungated
    finish: Callable[[torch.Tensor], torch.Tensor]

    def eager(self) -> torch.Tensor:
        y = self.finish(self.partial)
        return y * self.gate if self.gate is not None else y


class _Expert(nn.Module):
    def __init__(self, inter: int, hidden: int, device: torch.device | str) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.up = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.down = nn.Parameter(torch.empty(hidden, inter, dtype=torch.bfloat16, device=device))


class _Shared(nn.Module):
    def __init__(self, inter: int, hidden: int, gated: bool, device: torch.device | str) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.up = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.down = nn.Parameter(torch.empty(hidden, inter, dtype=torch.bfloat16, device=device))
        self.expert_gate = nn.Parameter(torch.empty(1, hidden, dtype=torch.bfloat16, device=device)) if gated else None


class _Router(nn.Module):
    def __init__(self, num_experts: int, hidden: int, dtype: torch.dtype, device: torch.device | str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden, dtype=dtype, device=device))


class MoE(nn.Module):
    """Parameters ``router.weight``, ``experts.{e}.{gate,up,down}``, ``shared.{gate,up,down,expert_gate}``
    under ``<ns>.mlp.``, allocated on ``device`` at full logical shape."""

    def __init__(self, cfg: ModelConfig, spec: MlpSpec, ns: str, table: OpTable, device: torch.device | str) -> None:
        super().__init__()
        self.spec, self.ns = spec, ns
        hidden = cfg.hidden
        vocab = {t.name: t for t in moe_vocabulary(ns, spec, hidden)}
        self.router = _Router(spec.num_experts, hidden, torch_dtype(vocab[f"{ns}.mlp.router.weight"].dtype), device)
        if spec.routing == "sigmoid_noaux_bias_select":
            self.router.register_parameter("expert_bias", nn.Parameter(
                torch.zeros(spec.num_experts, dtype=torch.float32, device=device), requires_grad=False))
        self.experts = nn.ModuleList(_Expert(spec.intermediate_size, hidden, device) for _ in range(spec.num_experts))
        self.shared = _Shared(spec.shared_intermediate, hidden, spec.shared_expert_gate, device) if spec.shared_intermediate else None
        # Store this rank's contiguous expert range; None means all experts.
        self.ep_range: tuple[int, int] | None = None
        #: The free-alias hook. ``None`` until a build path calls ``ops/moe/moe_sm90/packed_experts.attach``;
        #: it returns ``(gate_up, down)`` or ``None``, and ``None`` means "stack".
        self.expert_views: Callable[[], tuple[torch.Tensor, torch.Tensor] | None] | None = None
        # geometry-free but PLACEMENT-bearing seams: ``shard_meta`` assigns them, never ``bind()``
        self.sp_gather = identity
        self.sp_scatter = identity
        self.bind(table)

    def bind(self, table: OpTable) -> None:
        """Resolve every op this module calls from ``table`` (construction, and again after ``shard()``
        wires the placement's EP / ETP twins into ``expert_mlp`` and ``combine``)."""
        site = f"{self.ns}.mlp"
        self.ops = table
        self.route_score = require(table, "moe.route_score", f"{site}.score")
        self.route_select = require(table, "moe.route_mechanics", f"{site}.mechanics")
        self.expert_mlp = require(table, "moe.expert_mlp", f"{site}.experts")
        self.shared_expert = require(table, "moe.shared_expert", f"{site}.shared") if self.shared is not None else None
        self.combine = require(table, "moe.combine", f"{site}.combine")

    def held_experts(self) -> list[nn.Module]:
        """Return this rank's experts in ascending global expert order."""
        return list(self.experts)

    # Reuse verified packed expert views to avoid stacking the full weights on every forward.

    def expert_weight_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate_up[E,2I,H], down[E,H,I])`` over the held experts. One call, one alias check."""
        packed = self.expert_views() if self.expert_views is not None else None
        if packed is not None:
            return packed
        held = self.held_experts()
        return (
            torch.stack([torch.cat([e.gate, e.up], dim=0) for e in held], dim=0),
            torch.stack([e.down for e in held], dim=0),
        )

    def gate_up_view(self) -> torch.Tensor:
        return self.expert_weight_views()[0]

    def down_view(self) -> torch.Tensor:
        return self.expert_weight_views()[1]

    def forward(
        self, x: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        # Gather replicated router/shared inputs; scatter outputs with matching gradient ownership.
        x = self.sp_gather(x)
        scores = self.route_score(x, self.router.weight)
        want = aux is not None
        if self.spec.routing == "sigmoid_noaux_bias_select":
            routing = self.route_select(scores, self.spec, want, expert_bias=self.router.expert_bias)
        else:
            routing = self.route_select(scores, self.spec, want)
        if want and routing.scores_full is not None:
            name = f"{self.ns}.mlp.router.scores_full"
            if name in aux:
                raise KeyError(f"aux entry {name!r} added twice in one forward")
            aux[name] = routing.scores_full
        gate_up, down = self.expert_weight_views()
        routed = self.expert_mlp(x, routing, gate_up, down)
        shared = None
        if self.shared_expert is not None:
            s = self.shared
            shared = self.shared_expert(x, s.gate, s.up, s.down, s.expert_gate)
        if routed.layout == "combined_local":
            if shared is not None and not isinstance(shared, torch.Tensor):
                raise TypeError("combined_local needs a full shared Tensor or None")
            local_shared = None if shared is None else self.sp_scatter(shared)
            combined = self.combine(routed, local_shared)
            # The old outer scatter returned fresh storage. Preserve that ownership when the
            # combine is an identity, including autograd outputs used by in-place residual joins.
            return combined.clone() if shared is None else combined
        return self.sp_scatter(self.combine(routed, shared))

    def describe(self) -> dict[str, str]:
        """``{op id: impl id}`` of the ops this module resolved (report material)."""
        ops = ["moe.route_score", "moe.route_mechanics", "moe.expert_mlp", "moe.combine"]
        if self.shared is not None:
            ops.insert(3, "moe.shared_expert")
        return {op: self.ops[op].impl_id for op in ops}


__all__ = ["ExpertOutputs", "SharedExpertPartial", "MoE"]
