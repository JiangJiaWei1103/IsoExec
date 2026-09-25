"""``LatentAttention``: absorbed multi-head latent attention, as an ``isoexec.nn`` component.

One forward, five stages -- the low-rank q and kv down projections, their latent norms, the up
projections into per-head q and the absorbed ``(w_uk, w_uv)`` weights, the rotation of the rope
lanes, the absorbed core over the latent cache, and the row-parallel out projection -- and every one
of them runs a callable out of a slot. The module does not ask which kernel it got; it asks its
slots, which were filled once, at ``apply_placement``, and recorded what filled them.

It is a FLEET component, beside ``attention.py`` and ``gdn.py``, for the same reasons those are
here: it is one architecture's row and several checkpoints' (GLM, and every DeepSeek-lineage model),
its shard declaration and its cache spec are facts about the KIND rather than about a model folder,
and a second copy in a second model folder is the drift this tier exists to remove. Nothing in it
mentions GLM.

It spent one release in ``models/glm4_7_flash_experimental/`` under a write boundary that stopped at
``isoexec/models/``, and its header there named the one import that proved it was in the wrong place:
``from ...nn import _seams``. This tier published ``Component`` and ``resolve`` so an author writing
a component it does not ship has an honest option, and published no way to build the two placement
seams every mixer needs -- so the one component actually taking that option had to reach into a
private module for its column-parallel input wire and its row-parallel K-reduction. Moving the file
would have HIDDEN that; the seam surface is public now (``nn/_seams.py::Seams``, reached here as
``self.seams`` exactly as an out-of-tier component reaches it), so the file moved and the gap closed
as two separate statements.

The arithmetic is the incumbent's, stage for stage
==================================================

``common/mla.py::LatentAttention`` is the oracle this component is compared against bitwise
(``models/glm4_7_flash_experimental/tests/test_forward_parity_cpu.py``), so the forward below
performs the same operations in the same order with the same operands. Two things are stated here that the incumbent leaves implicit,
and both are stated because a component owns them and a table-driven module did not:

* the ROTARY LANE ORDER. A checkpoint that stores its rope lanes as adjacent ``(real, imag)`` pairs
  is gathered into rotate-half coordinates before the rotation, on the queries and on the cached
  keys alike. Which of the two it is is DATA the constructor takes, never inferred from a shape.
* the LOCAL head count. At ``tp > 1`` ``q_up`` and ``kv_up`` split by query head, so this rank's up
  projections produce ``heads // tp`` heads and the views must say so. Only the component knows its
  own head count and the placement at once, which is why the activation arithmetic lives here --
  the same division of labour ``attention.py`` documents at length for the kv granule.
  MLA has no below-granule question of its own: the latent stream is REPLICATED, so there is no
  gather seam and no fraction of a head to reassemble.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..core.rope import RotaryTables, ensure_rope_freqs, rotary_freqs
from ..schema import Placement, SequenceContext, ShardAxis, StateSpec, col, replicated, row, torch_dtype
from . import _resolve
from ._slots import ResolvedOp
from .component import Component, PlacementError

#: Family policy, not an argument: every projection and latent gamma of this kind is held bf16.
HELD_DTYPE = "bf16"

#: How the two latent gammas are HELD. ``rms`` holds gamma itself; ``rms_zero_centered`` holds
#: ``gamma - 1`` and the kernel applies ``1 + w``. It SELECTS the ``norms.mla`` implementation at
#: placement, so the convention and the arithmetic cannot disagree.
NORM_CONVENTIONS = ("rms", "rms_zero_centered")

#: The rope lane layouts a checkpoint can store. ``interleaved`` means adjacent ``(real, imag)``
#: pairs, which are gathered into ``neox`` (rotate-half) coordinates before the rotation runs.
ROPE_STYLES = ("neox", "interleaved")


class LatentAttention(Component):
    """Absorbed multi-head latent attention over a packed (thd) batch.

    Parameters are the kind's logical sub-tensors, registered at GLOBAL shape on ``device``, in the
    checkpoint vocabulary's order: ``q_down``, ``q_norm``, ``q_up``, ``kv_down``, ``kv_norm``,
    ``kv_up``, ``o``. The inspection walk reads that order straight off ``named_parameters()``.

    Construction resolves nothing, imports no kernel and touches no device: everything that is a
    function of the placement, the arch or the side happens in ``apply_placement``.

    Args:
        hidden: the residual width the down projections read and the out projection writes.
        heads: query heads. The latent key/value stream is shared by all of them.
        q_lora_rank: the rank of the query down projection, and the width its gamma normalizes.
        kv_lora_rank: the rank of the shared key/value latent, and the width its gamma normalizes.
        qk_nope_head_dim: the per-head query/key width that does NOT rotate.
        qk_rope_head_dim: the per-head query/key width that does. The rotary dim IS this number.
        v_head_dim: the per-head value width the out projection contracts.
        rope_theta: the rotary base. With ``rope_style`` it content-addresses the fp32 angle table.
        rope_style: how the CHECKPOINT stores the rotary lanes. See :data:`ROPE_STYLES`; it is data
            handed to the rotation, never inferred from a shape.
        norm_convention: how the two latent gammas are HELD. See :data:`NORM_CONVENTIONS`.
        eps: the latent-norm epsilon, inside the square root; part of the rounding schedule.
        device: ``"meta"`` by default. Construction allocates no bytes.
    """

    #: ``{slot: op id}``. Two things about this set are worth reading twice.
    #:
    #: There is no ``kv_gather``: the latent stream is REPLICATED, so no rank ever holds a fraction
    #: of a head to reassemble, and the below-granule question ``attention.py`` documents
    #: at length does not arise here.
    #:
    #: The two latent norms are TWO slots under ONE op id, because they normalize two different
    #: widths -- the query rank and the kv rank, 768 and 512 on the released GLM. ``norms.mla``
    #: SELECTS on the normalized width (``ops/norms/resolve.py``: recipe v1 has a forward for a
    #: closed set of widths and refuses the rest), so a single slot resolved at one of the two
    #: widths would be checked against the wrong one and, on an arch where exactly one of them is
    #: served, would bind a kernel that has no forward for the other.
    SLOT_OPS = MappingProxyType(
        {
            "mm": "mm",
            "q_latent_norm": "norms.mla",
            "kv_latent_norm": "norms.mla",
            "rope": "rope.apply",
            "core": "attention.core.mla",
            "row_parallel": "collectives.row_parallel",
            "tp_copy": "collectives.tp_copy",
        }
    )
    SLOTS = tuple(SLOT_OPS)

    #: No context-parallel form, and the reason is what has been PROVED rather than what could be
    #: written. The seam the fleet qualifies is a gather in front of ``attention.core.gqa``
    #: (``nn/attention.py``, ``ops/collectives/spec.py::CP_LAYOUT``), and this kind's core is
    #: ``attention.core.mla``: the absorbed latent stream would have to be gathered and the rows
    #: selected under a different head geometry, and no gate has run one. ``runtimes/parallel.py::
    #: _refuse_component_context_parallel`` states the same admission over the tree ("only
    #: attention.core.gqa is wrapped"), so a GLM row refuses in both tiers for one reason.
    NO_CONTEXT_PARALLEL = "only attention.core.gqa has a qualified cp_gather; the absorbed latent core has none"

    def __init__(
        self,
        *,
        hidden: int,
        heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_theta: float,
        rope_style: str = "neox",
        norm_convention: str = "rms",
        eps: float = 1e-5,
        device: torch.device | str = "meta",
    ) -> None:
        widths = (hidden, heads, q_lora_rank, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim)
        if min(widths) < 1:
            raise ValueError(f"LatentAttention: every width must be >= 1, got {widths}")
        if rope_style not in ROPE_STYLES:
            raise ValueError(f"LatentAttention: rope_style must be one of {ROPE_STYLES}, got {rope_style!r}")
        if norm_convention not in NORM_CONVENTIONS:
            raise ValueError(
                f"LatentAttention: norm_convention must be one of {NORM_CONVENTIONS}, got {norm_convention!r}"
            )
        super().__init__()
        self.hidden, self.heads = hidden, heads
        self.q_lora_rank, self.kv_lora_rank = q_lora_rank, kv_lora_rank
        self.qk_nope_head_dim, self.qk_rope_head_dim = qk_nope_head_dim, qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.rope_theta, self.rope_style = float(rope_theta), rope_style
        self.norm_convention, self.eps = norm_convention, float(eps)
        # The softmax scale is over the WHOLE query width -- the un-rotated half plus the rotated
        # half -- because the absorbed core scores both halves against the one latent stream.
        self.scale = 1.0 / math.sqrt(self.head_dim)
        #: Local ACTIVATION head count; the global one until apply_placement narrows it.
        self.heads_local = heads

        dtype = torch_dtype(HELD_DTYPE)
        shapes: tuple[tuple[str, tuple[int, ...]], ...] = (
            ("q_down", (q_lora_rank, hidden)),
            ("q_norm", (q_lora_rank,)),
            ("q_up", (heads * self.head_dim, q_lora_rank)),
            ("kv_down", (kv_lora_rank + qk_rope_head_dim, hidden)),
            ("kv_norm", (kv_lora_rank,)),
            ("kv_up", (heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank)),
            ("o", (hidden, heads * v_head_dim)),
        )
        for role, shape in shapes:
            self.register_parameter(role, nn.Parameter(torch.empty(shape, dtype=dtype, device=device)))

        # The angle table is a pure function of (theta, rotary_dim) and carries no state. The
        # STYLE recorded on it is ``neox``: whatever the checkpoint's lane order is, the operands
        # this component hands the rotation are already in rotate-half coordinates (see `forward`),
        # and a table that claimed otherwise would describe a rotation nobody runs.
        self._rotary = RotaryTables(
            rotary_dim=qk_rope_head_dim,
            style="neox",
            theta=self.rope_theta,
            fn=lambda positions: rotary_freqs(positions, self.rope_theta, qk_rope_head_dim),
        )

    # -- declarations -----------------------------------------------------------------------------

    @property
    def head_dim(self) -> int:
        """The query/key width one head carries: the un-rotated half plus the rotated half."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """The down projections and their gammas are REPLICATED; the up projections split by head.

        No ``sum_over_tp`` on either gamma, and that is the difference from a per-head q/k norm:
        these two normalize a LATENT that every rank computes whole from a replicated projection,
        so each rank's weight gradient for them is already complete rather than a partial over a
        slice. A ``sum_over_tp`` here would count each gradient ``tp`` times.
        """
        h = self.heads
        return {
            "q_down": replicated(),
            "q_norm": replicated(),
            "q_up": col(units=h),
            "kv_down": replicated(),
            "kv_norm": replicated(),
            "kv_up": col(units=h),
            "o": row(),
        }

    def state_specs(self) -> tuple[StateSpec, ...]:
        """The paged LATENT cache of one absorbed MLA row.

        ONE entry per token, holding ``[c_kv | k_pe]`` concatenated -- not a key entry and a value
        entry, because the absorbed form never materializes per-head keys or values: the core reads
        the latent and the up-projection weights. It is REPLICATED rather than head-sharded for the
        same reason: every rank's heads score against the same latent stream.
        """
        return (
            StateSpec(
                "kv_latent",
                (self.kv_lora_rank + self.qk_rope_head_dim,),
                HELD_DTYPE,
                "per_token",
                "all",
                shard=replicated(),
            ),
        )

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "mla",
            "hidden": self.hidden,
            "heads": self.heads,
            "q_lora_rank": self.q_lora_rank,
            "kv_lora_rank": self.kv_lora_rank,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "v_head_dim": self.v_head_dim,
            "head_dim": self.head_dim,
            "rope_theta": self.rope_theta,
            "rope_style": self.rope_style,
            "norm_convention": self.norm_convention,
            "eps": self.eps,
            "held_dtype": HELD_DTYPE,
        }

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        site = self.site
        tp = placement.tp.size
        if placement.sp:
            # SEQUENCE PARALLELISM is refused rather than approximated. This row's ``tp_copy`` sits
            # AFTER the down projections (see ``forward``), so under SP it would gather the LATENT
            # while the token count the per-head views are built from is still this rank's chunk --
            # a shape error mid-forward at best, and a rearranged batch at worst. Making it work is
            # a real design question (gather the residual in front of the row, or keep the whole
            # row chunked and gather nothing), not a line to add here; the incumbent
            # ``common/mla.py`` has no answer for it either. Refusing names it.
            raise PlacementError(
                f"{site}: this MLA row has no sequence-parallel form. Its column-parallel wire sits after "
                f"the replicated down projections, so an SP gather there would not match the token count "
                f"the head views are built from; place this model with sp=False."
            )
        if self.heads % tp:
            raise PlacementError(
                f"{site}: {self.heads} query heads do not divide tp={tp}; an MLA row's up projections "
                f"split by whole heads and a fractional shard has no absorbed core"
            )
        self.heads_local = self.heads // tp

        # Placement movement, from the Placement this component receives once.
        seams = self.seams
        self.slots.tp_copy = seams.tp_copy()
        self.slots.row_parallel = seams.row_parallel()

        # Stateless arithmetic, through the family facades. Arch selection happens HERE.
        self.slots.mm = _resolve.resolve("mm", site=f"{site}.projections")
        # ``width`` is a FACT and not an input, for the reason ``norm.py`` states: the
        # SM90 recipe has a forward for a closed set of normalized widths, so the family needs it to
        # choose, while the width itself is a shape both peers already agree on through the config.
        def latent_norm(role: str, width: int) -> ResolvedOp:
            return _resolve.resolve(
                "norms.mla",
                site=f"{site}.{role}",
                inputs={"eps": self.eps},
                convention=self.norm_convention,
                facts={"width": width},
            )

        self.slots.q_latent_norm = latent_norm("q_norm", self.q_lora_rank)
        self.slots.kv_latent_norm = latent_norm("kv_norm", self.kv_lora_rank)
        self.slots.rope = _resolve.resolve(
            "rope.apply",
            site=f"{site}.positional",
            # ``style`` is the rotation the component RUNS, and it is rotate-half whatever the
            # checkpoint stores: the stored lane order is applied by the gather in ``forward``,
            # BEFORE the rotation, so it is not a fact this family selects on. It reaches model
            # identity through ``facts()['rope_style']``, which is where a configuration value
            # belongs -- the incumbent carries the same value on ``schema.MLA.rope_style``.
            inputs={"style": "neox", "rotary_dim": self.qk_rope_head_dim, "theta": self.rope_theta},
            facts={
                "style": "neox",
                "rotary_dim": self.qk_rope_head_dim,
                "theta": self.rope_theta,
                "mrope_section": None,
                "mrope_interleaved": False,
                "qk_norm": None,
            },
        )

        # Engine state. The paged core reads the host's latent cache, an object this component must
        # never see, so the slot stays unbound and the adapter's attach_core fills it.
        if placement.side == "engine":
            self.slots.declare_unbound("core", "the engine adapter calls attach_core with its cache-aware core")
        else:
            self.slots.core = _resolve.resolve(
                "attention.core.mla",
                site=f"{site}.core",
                inputs={"scale": self.scale, "head_dim": self.head_dim, "kv_lora_rank": self.kv_lora_rank},
            )

    def attach_core(self, resolved: ResolvedOp) -> None:
        """The adapter's ONE injection point: a cache-aware ``attention.core.mla``.

        Takes a :class:`~isoexec.nn._slots.ResolvedOp` rather than a bare callable so the engine's
        kernel arrives WITH its provenance. Refuses a core that is already filled: a trainer's core
        is resolved at placement, and overwriting it would be a silent kernel swap on a gradient path.
        """
        self.require_placed("attach_core")
        declared = self.slots.op_of("core")
        if resolved.op != declared:
            raise PlacementError(
                f"{self.site}.core takes {declared!r}, not {resolved.op!r}: a core attached under another "
                f"op id would digest as that op and be compared against the wrong peer entry"
            )
        if "core" not in self.slots.unfilled():
            raise PlacementError(
                f"{self.site}.core is already filled by {self.slots.resolved()['core'].provider}; "
                f"attach_core fills an unbound core, it does not replace a resolved one"
            )
        self.slots.core = resolved

    # -- forward ----------------------------------------------------------------------------------

    def forward(self, x: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        """``x [T, H]`` -> ``[T, H]``, through the latent.

        The TP wire sits AFTER the down projections and their norms, not in front of the row: both
        down projections are replicated, so every rank computes the same latent from the same bytes
        and there is no partial input gradient for them to sum. The wire belongs exactly where the
        up projections branch into head shards, which is where it is.
        """
        t, heads, mm = x.shape[0], self.heads_local, self.slots.mm
        nope, rope_dim, v_dim = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        tp_copy = self.slots.tp_copy

        q_latent = self.slots.q_latent_norm(mm(x, self.q_down), self.q_norm, self.eps)
        q = mm(tp_copy(q_latent), self.q_up).view(t, heads, self.head_dim)
        q_nope, q_pe = q.split((nope, rope_dim), dim=-1)

        kv = mm(x, self.kv_down)
        c, k_pe = kv.split((self.kv_lora_rank, rope_dim), dim=-1)
        c = tp_copy(self.slots.kv_latent_norm(c, self.kv_norm, self.eps))
        k_pe = tp_copy(k_pe).unsqueeze(1)

        q_pe, k_pe = self._rotate(q_pe, k_pe, seq)

        # The absorbed form: the core never materializes per-head keys or values, it reads the
        # latent and the two halves of the up-projection weight.
        weight = self.kv_up.view(heads, nope + v_dim, self.kv_lora_rank)
        out = self.slots.core(
            q_nope, q_pe, c, k_pe.squeeze(1), weight[:, :nope], weight[:, nope:], seq, self.scale
        )
        return self.slots.row_parallel(out.reshape(t, heads * v_dim), self.o)

    def _rotate(self, q_pe: torch.Tensor, k_pe: torch.Tensor, seq: SequenceContext):
        """The rotary stage, in the coordinates the ROTATION uses rather than the ones stored.

        A rope binding that reads the raw interleaved lanes itself says so, and then it is handed
        them with the checkpoint's own lane order as data -- which saves the two gather copies and
        the angle table, and produces the same rotate-half output the branch below produces. A
        binding that does not gets rotate-half operands, because that is the one rotation
        ``rope.apply`` states.
        """
        rope = self.slots.rope
        if getattr(rope, "accepts_interleaved_pairs", False):
            return rope(
                q_pe, k_pe, None, style="neox", rotary_dim=self.qk_rope_head_dim, seq=seq, input_pairs=self.rope_style
            )
        angles = ensure_rope_freqs(seq, self._rotary)
        if self.rope_style == "interleaved":
            # Adjacent (real, imag) pairs -> rotate-half coordinates, on the queries and on the
            # cached keys alike. Doing it to one and not the other is a plausible-looking model.
            q_pe = q_pe.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
            k_pe = k_pe.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        return rope(q_pe, k_pe, angles, style="neox", rotary_dim=self.qk_rope_head_dim, seq=seq)

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden}, heads={self.heads}, q_lora={self.q_lora_rank}, "
            f"kv_lora={self.kv_lora_rank}, qk={self.qk_nope_head_dim}+{self.qk_rope_head_dim}, "
            f"v={self.v_head_dim}, rope_style={self.rope_style!r}, norm={self.norm_convention!r}"
        )


__all__ = ["HELD_DTYPE", "NORM_CONVENTIONS", "ROPE_STYLES", "LatentAttention"]
