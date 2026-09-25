"""What travels BETWEEN the mixture ops: three runtime carriers, and nothing else.

``moe.route_mechanics`` hands a :class:`RoutingResult` to ``moe.expert_mlp``, which hands an
:class:`ExpertOutputs` to ``moe.combine``; a shared expert whose fixed-tree reduction is deferred to
that combine travels as a :class:`SharedExpertPartial`. Every implementation of those op ids
produces or consumes one of the three -- the eager trainer stages (``ops/moe/eager.py``), the
references (``ops/moe/reference.py``), the sm90 kernels and the expert-parallel owners -- so the
three live in the family that defines the op ids rather than in the module of any one implementation.

They are RUNTIME VALUES, not configuration: they carry tensors, they are rebuilt every forward, and
nothing in ``schema/`` knows they exist.

They lived in ``common/moe/layer.py`` and ``common/moe/routing.py`` -- defined by the composition
that consumed them -- until the reference arm came to sit beside its families
(``docs/nn-component-api.md`` section 9, migration step 2). The composition tier reads them
DUCK-TYPED now (``routed.layout``, ``routing.scores_full``), which is the same inversion ``ops/mm/packed_proj.py`` and
``ops/moe/moe_sm90/packed_experts.py`` already use in the other direction: the tier that may not
import reaches for a name, never for a module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass(frozen=True)
class RoutingResult:
    """What every routing function returns. A runtime value, not config: it is the output of the
    ``moe.route_mechanics`` region and it travels from there to ``moe.expert_mlp``."""

    indices: torch.Tensor  # [T, k] int32
    probs: torch.Tensor  # [T, k] fp32
    scores_full: torch.Tensor | None  # [T, E] fp32; collected only when the binding requests aux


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


__all__ = [
    "ExpertOutputs",
    "RoutingResult",
    "SharedExpertPartial",
]
