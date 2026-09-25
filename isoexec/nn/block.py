"""``DecoderBlock``: one decoder row -- norm, mixer, residual, norm, MLP, residual.

For ``h [T, H]`` it computes::

    h = residual_attn(h, mixer(pre_attn_norm(h), seq))
    h = residual_mlp(h, mlp(pre_mlp_norm(h), seq, aux))

That sentence is every decoder in the fleet, which is why the row lives in this tier and not in each
model folder: the hybrid's choice of GDN or attention, of mixture or dense MLP, is which MODULES the
caller hands in, and a folder that also wrote the row would be copying these thirty lines to express
nothing of its own. The block never asks what its two sublayers are, so adding a mixer kind is
ordinary Python in the caller rather than a switch to extend here.

What a COMPOSITE owes, beyond a leaf component: nothing the base class does not already give it.
It declares no tensors (the four children declare their own), and it does NOT place its children --
``nn.place`` reaches them by their own module path, with their own site, and a block that placed
them itself would be refused for re-entry when the walk arrived. The one thing a composite must not
do is restructure its PARENT during placement; pruning inside its own subtree is fine, and the
mixture does exactly that.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..schema import Placement, SequenceContext
from . import _resolve
from .component import Component
from .norm import RMSNorm


class DecoderBlock(Component):
    """One decoder row: the two residual seams around a mixer and an MLP.

    The residual add is a SLOT rather than ``h + y``. It is the op ``residual.add.attn`` /
    ``residual.add.mlp`` names -- one bf16 round at the join, after the sublayer output is cast at
    its own boundary -- and a row that spelled it inline would leave those two op ids with no owner
    in the composition and nothing for a peer comparison to read. The two ids are separate because
    the contract still types them by site; what they resolve to is one binding, and collapsing them
    is a contract-side change (``docs/nn-component-api.md`` section 6).

    Registration order IS the logical order of the row's tensors, and the inventory reads it
    straight off ``named_parameters()``: ``pre_attn_norm``, ``mixer``, ``pre_mlp_norm``, ``mlp``.

    Args:
        mixer: the module the first sublayer runs, called ``mixer(h, seq)``.
        mlp: the module the second sublayer runs, called ``mlp(h, seq, aux)``.
        hidden: the residual width both norms normalize.
        eps: the RMS epsilon of both pre-norms -- part of the pinned rounding schedule.
        convention: how both gammas are HELD. See :class:`~isoexec.nn.norm.RMSNorm`.
        device: ``"meta"`` by default -- construction allocates no bytes and resolves no op.
    """

    SLOT_OPS: Mapping[str, str] = MappingProxyType(
        {"residual_attn": "residual.add.attn", "residual_mlp": "residual.add.mlp"}
    )
    SLOTS = tuple(SLOT_OPS)

    #: PER TOKEN for the part this kind owns: a decoder row composes its children and adds two
    #: residuals, and an add is a function of one row. Whether the ROW as a whole may be placed at
    #: cp>1 is its children's statement, asked of each of them by ``Component.apply_placement`` --
    #: a GDN mixer or a mixture refuses there, which is the same admission
    #: ``runtimes/parallel.py::_refuse_component_context_parallel`` states over the whole tree.
    CONTEXT_PARALLEL = "per token: the residual joins are pointwise; each child states its own form"

    def __init__(
        self,
        *,
        mixer: nn.Module,
        mlp: nn.Module,
        hidden: int,
        eps: float = 1e-6,
        convention: str = "rms_zero_centered",
        device: torch.device | str = "meta",
    ) -> None:
        for role, sublayer in (("mixer", mixer), ("mlp", mlp)):
            if not isinstance(sublayer, nn.Module):
                raise TypeError(
                    f"DecoderBlock: {role} must be an nn.Module, got {type(sublayer).__name__}. A bare "
                    f"callable would register no parameters, so the row's tensors would be missing from "
                    f"the inventory and from every shard plan built off it."
                )
        super().__init__()
        self.hidden, self.eps, self.convention = hidden, float(eps), convention
        self.pre_attn_norm = RMSNorm(hidden=hidden, eps=eps, convention=convention, role="pre_attn", device=device)
        self.mixer = mixer
        self.pre_mlp_norm = RMSNorm(hidden=hidden, eps=eps, convention=convention, role="pre_mlp", device=device)
        self.mlp = mlp

    # -- declarations -----------------------------------------------------------------------------

    def facts(self) -> Mapping[str, Any]:
        """The row's own configuration. The sublayers' is on the sublayers, at their own sites."""
        return {"kind": "decoder_block", "hidden": self.hidden, "eps": self.eps, "convention": self.convention}

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        del placement  # a residual join is elementwise: no seam, no side dependence, no degree
        self.slots.residual_attn = _resolve.resolve("residual.add.attn", site=f"{self.site}.seam_attn.residual")
        self.slots.residual_mlp = _resolve.resolve("residual.add.mlp", site=f"{self.site}.seam_mlp.residual")

    # -- forward ----------------------------------------------------------------------------------

    def forward(
        self, h: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """``aux`` is the trainer's side-output dict, threaded to the MLP half and written in place
        by the rows that produce one. It is an output-collection choice, never a numerics fork."""
        h = self.slots.residual_attn(h, self.mixer(self.pre_attn_norm(h), seq))
        return self.slots.residual_mlp(h, self.mlp(self.pre_mlp_norm(h), seq, aux))

    def extra_repr(self) -> str:
        return f"hidden={self.hidden}, eps={self.eps}, convention={self.convention!r}"


__all__ = ["DecoderBlock"]
