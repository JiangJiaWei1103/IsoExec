"""``MLP``: the dense gated MLP, written out.

For ``x [T, H]`` it computes ``row_parallel(act(mm(x, gate), mm(x, up)), down)`` -- two fc1 GEMMs,
the activation, and the row-parallel fc2 -- and each stage runs a callable out of a slot.

``gate`` and ``up`` are two tensors and two GEMMs, not one packed fc1. That is the census shape the
dense rows ship: a mixture row's SHARED expert packs its fc1, a dense row does not, and holding them
apart here keeps the dense vocabulary's two logical names answering to two parameters.

There is nothing for this kind to own that the sharder does not already know. Its one sharded axis
is the intermediate width, which is element-wise divisible -- no head granule, so no below-units
question, and therefore no gather seam and no local ACTIVATION geometry distinct from the parameter
geometry. A dense MLP is also position-independent, so the whole placement reaches it as two wires:
the column-parallel input copy and the row-parallel fc2 reduction.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..schema import Placement, SequenceContext, ShardAxis, col, row, torch_dtype
from . import _resolve
from .component import Component

#: Family policy, not an argument: both fc1 projections and the fc2 are held bf16.
HELD_DTYPE = "bf16"

#: The activations this kind admits. ``silu_mul`` is ``silu(gate) * up``, folded in fp32 and rounded
#: once; it is the op ``mlp.act`` names, and a second entry here would need its own op id.
ACTIVATIONS = ("silu_mul",)


class MLP(Component):
    """The dense (non-mixture) gated MLP over a packed (thd) batch.

    Parameters are the kind's logical sub-tensors, registered at GLOBAL shape on ``device``:
    ``gate``, ``up``, ``down``, in the checkpoint vocabulary's order, which the inspection walk reads
    straight off ``named_parameters()``.

    Construction resolves nothing, imports no kernel and touches no device: everything that is a
    function of the placement, the arch or the side happens in ``apply_placement``.

    Args:
        hidden: the residual width fc1 reads and fc2 writes.
        intermediate: the fc1 width -- the axis tensor parallelism splits.
        activation: which ``mlp.act`` this row runs. See :data:`ACTIVATIONS`.
        device: ``"meta"`` by default. Construction allocates no bytes.
    """

    SLOT_OPS = MappingProxyType(
        {
            "mm": "mm",
            "act": "mlp.act",
            "row_parallel": "collectives.row_parallel",
            "tp_copy": "collectives.tp_copy",
        }
    )
    SLOTS = tuple(SLOT_OPS)

    #: PER TOKEN, so a context-parallel cut changes nothing this kind computes. Every stage here --
    #: the gate/up projections, the activation, and the fixed-tree K reduction of the down projection
    #: -- is a function of ONE token's row, so the rows this rank holds after the cut are exactly the
    #: rows it would have computed for them at cp=1, and there is no seam to build. That is a real
    #: statement and not a waiver of :attr:`~isoexec.nn.Component.CONTEXT_PARALLEL`: the stage whose
    #: result is NOT a function of one row is attention, and that is where the gather lives
    #: (``nn/attention.py``). A kind whose arithmetic does cross tokens inherits ``None`` and refuses
    #: -- ``GDN``'s recurrence and ``MoE``'s dispatch each say so in their own words.
    CONTEXT_PARALLEL = "per token: every stage is a function of one row, so a CP cut moves no arithmetic"

    def __init__(
        self,
        *,
        hidden: int,
        intermediate: int,
        activation: str = "silu_mul",
        device: torch.device | str = "meta",
    ) -> None:
        if min(hidden, intermediate) < 1:
            raise ValueError(f"MLP: hidden/intermediate must be >= 1, got {(hidden, intermediate)}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"MLP: activation must be one of {ACTIVATIONS}, got {activation!r}")
        super().__init__()
        self.hidden, self.intermediate, self.activation = hidden, intermediate, activation
        dtype = torch_dtype(HELD_DTYPE)
        shapes = (("gate", (intermediate, hidden)), ("up", (intermediate, hidden)), ("down", (hidden, intermediate)))
        for role, shape in shapes:
            self.register_parameter(role, nn.Parameter(torch.empty(shape, dtype=dtype, device=device)))

    # -- declarations -----------------------------------------------------------------------------

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """fc1 splits along its output rows, fc2 along the dim it contracts.

        No ``units``: the intermediate width has no indivisible granule, so nothing here can fall
        below one and the below-units policy never has a question to answer.
        """
        return {"gate": col(), "up": col(), "down": row()}

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "mlp",
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "activation": self.activation,
            "held_dtype": HELD_DTYPE,
        }

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        site = self.site
        # gate and up are COLUMN-parallel: ONE tp_copy for both, so autograd accumulates the two
        # partial input gradients before the single backward tree rather than folding two trees.
        seams = self.seams
        self.slots.tp_copy = seams.tp_copy()
        self.slots.row_parallel = seams.row_parallel()
        self.slots.mm = _resolve.resolve("mm", site=f"{site}.fc1")
        # No inputs on `act`: the activation is not a value handed to the callable, it is which
        # callable this is, which `(impl, version)` already says. The constructor validated it
        # against the family's domain; restating it here is the second copy that can drift.
        self.slots.act = _resolve.resolve("mlp.act", site=f"{site}.act", facts={"activation": self.activation})

    # -- forward ----------------------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor, seq: SequenceContext | None = None, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """``seq`` and ``aux`` are the uniform sublayer arguments a row's MLP half is called with: a
        dense MLP is position-independent and writes no aux entry, so it reads neither."""
        del seq, aux
        xc = self.slots.tp_copy(x)
        g = self.slots.mm(xc, self.gate)
        u = self.slots.mm(xc, self.up)
        return self.slots.row_parallel(self.slots.act(g, u), self.down)

    def extra_repr(self) -> str:
        return f"hidden={self.hidden}, intermediate={self.intermediate}, activation={self.activation!r}"


__all__ = ["ACTIVATIONS", "HELD_DTYPE", "MLP"]
