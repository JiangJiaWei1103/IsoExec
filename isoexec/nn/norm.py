"""``RMSNorm``: one gamma, one convention, one op.

The norm convention is a CONSTRUCTOR INPUT here, not a string carried on a block and looked up at
bind time. It is the weights' identity -- the +-1 mapping ``check_convention`` guards, and the
mapping the checkpoint loader's value transform applies -- so it belongs with the parameter's owner,
and the loader reads it from the same attribute the kernel is selected by.

Both values of ``CONVENTIONS`` resolve. ``resolve`` SELECTS the implementation whose declaration
states the convention this norm holds its gamma in (``ops/norms/reference.py::NORM_CONVENTIONS`` on a
non-accelerator host), so a plain-gamma family and a zero-centred one are the same component with a
different constructor argument and no special case anywhere between here and the arithmetic.

``role`` exists only because the contract still types the op id by site: ``norms.rms.pre_attn`` and
``norms.rms.pre_mlp`` and ``norms.rms.final`` are three ids for one kernel, distinguished by where
they run. The module path already says where a norm runs, so collapsing the three is a contract-side
change (``docs/nn-component-api.md`` section 6) and is not assumed here -- until it happens the
component has to say which of the three it is, and saying it is better than inferring it from the
attribute name it happens to be registered under.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from ..schema import Placement, ShardAxis, replicated, torch_dtype
from . import _resolve
from .component import Component

#: The three sites the contract types ``norms.rms`` by.
ROLES = ("pre_attn", "pre_mlp", "final")

#: The conventions a gamma can be held in. ``rms_zero_centered`` holds ``gamma - 1``.
CONVENTIONS = ("rms_zero_centered", "rms")

#: Family policy, not an argument: a gamma is held bf16 on both sides of the composition.
HELD_DTYPE = "bf16"


class RMSNorm(Component):
    """Root-mean-square normalization over the last dimension, with a learned per-channel gamma.

    ``eps`` is inside the square root and is part of the pinned rounding schedule, not a tolerance.

    Args:
        hidden: the normalized width; the gamma is ``[hidden]``.
        eps: added to the mean square before the reciprocal square root.
        convention: how the gamma is HELD. ``rms_zero_centered`` holds ``gamma - 1`` and the kernel
            applies ``1 + w`` (HF Qwen3.5); ``rms`` holds gamma itself. It SELECTS the
            implementation at placement -- the one whose own declaration states it -- and refuses by
            name when nothing on the live arch states it.
        role: which of the three site-typed ``norms.rms.*`` op ids this norm executes.
        device: ``"meta"`` by default -- construction allocates no bytes and touches no device.
    """

    SLOTS = ("norm",)

    #: PER TOKEN: the normalization reduces over the HIDDEN width of one row and over nothing else,
    #: so a context-parallel cut hands this rank a subset of the rows and each one normalizes to the
    #: bits it would have at cp=1. See ``nn/mlp.py`` for why a statement of this shape is a form and
    #: not a waiver.
    CONTEXT_PARALLEL = "per token: the reduction is over one row's hidden width, never across tokens"

    def __init__(
        self,
        *,
        hidden: int,
        eps: float = 1e-6,
        convention: str = "rms_zero_centered",
        role: str = "pre_attn",
        device: torch.device | str = "meta",
    ) -> None:
        if hidden < 1:
            raise ValueError(f"RMSNorm: hidden must be >= 1, got {hidden}")
        if convention not in CONVENTIONS:
            raise ValueError(f"RMSNorm: convention must be one of {CONVENTIONS}, got {convention!r}")
        if role not in ROLES:
            raise ValueError(f"RMSNorm: role must be one of {ROLES}, got {role!r}")
        super().__init__(slot_ops={"norm": f"norms.rms.{role}"})
        self.hidden, self.eps, self.convention, self.role = hidden, float(eps), convention, role
        self.weight = nn.Parameter(torch.empty(hidden, dtype=torch_dtype(HELD_DTYPE), device=device))

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """The gamma is whole on every rank: it multiplies a replicated channel axis."""
        return {"weight": replicated()}

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "rms_norm",
            "hidden": self.hidden,
            "eps": self.eps,
            "convention": self.convention,
            "role": self.role,
            "held_dtype": HELD_DTYPE,
        }

    def _place(self, placement: Placement) -> None:
        del placement  # a norm is elementwise over the channel axis: no seam, no side dependence
        site = f"{self.site}.norm"
        op = self.slots.op_of("norm")
        # ``width`` is a FACT and not an input: the SM90 recipe has a forward for a closed set of
        # normalized widths and refuses the rest, so the family needs it to choose -- while the
        # width itself is a shape both peers already agree on through the config, not a decision
        # either of them made. See ``isoexec.nn._resolve.resolve``.
        self.slots.norm = _resolve.resolve(
            op, site=site, inputs={"eps": self.eps}, convention=self.convention, facts={"width": self.hidden}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.slots.norm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"hidden={self.hidden}, eps={self.eps}, convention={self.convention!r}, role={self.role!r}"


__all__ = ["CONVENTIONS", "HELD_DTYPE", "ROLES", "RMSNorm"]
