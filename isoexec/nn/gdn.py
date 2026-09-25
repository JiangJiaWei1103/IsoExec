"""``GDN``: the gated delta-net mixer, written out.

One forward, five stages -- the fused ``q|k|v|z|beta|alpha`` in-projection, the short causal
convolution, the recurrent delta-rule core, the gated output norm, the row-parallel out projection
-- and every one of them runs a callable out of a slot. The module does not ask which kernel it got;
it asks its slots, which were filled once, at ``apply_placement``, and recorded what filled them.

Three things about this kind are load-bearing and easy to get silently wrong.

The conv channel axis is SEGMENTED, not uniform
===============================================

``conv_w`` is ``[2 * key_dim + value_dim, 1, conv_kernel]``: one depthwise filter per channel of the
``q | k | v`` concat the in-projection produces. The three segments do NOT have the same unit count
-- q and k count KEY heads, v counts VALUE heads -- and on every shipped Qwen3.5 geometry
``value_heads != key_heads``, so the segment boundaries do not fall where a uniform column split
would put them. Splitting ``conv_w`` as one column axis therefore hands a rank the filters of some
other rank's heads, which is arithmetic that still runs. The axis says ``segments=`` for exactly
that reason (``common/vocabulary.py::gdn_vocabulary``, ``weights.py`` sharp edge 7).

The cpr state machine, and why ``chunk_size`` is not an argument here
=====================================================================

The contracted algorithm is cpr: a chunked-parallel recurrence whose per-request state resumes only
at a CHUNK BOUNDARY (``StateSpec.reuse == "align"``), the chunk phase anchoring at per-request
position 0 so the trainer's stateless forward and the engine's resumed one traverse the same chunk
grid. That chunk length is the cpr kernel's ``FLA_CHUNK_SIZE``: a KERNEL PIN, implied by the core's
``(impl, version)``, not a fact about the model. It used to be a config field as well, and the two
copies were compared -- ``ops/gdn/__init__.py::gdn_core`` still refuses a model ``chunk_size`` that
differs from ``fla_chunk_size()``. A comparison is what two copies buy; one copy needs none, so the
constructor does not take it and the core slot is called without it (see :meth:`_core_stage`).

CONTEXT PARALLELISM is refused outright
=======================================

A CP cut splits one request's tokens across ranks. The recurrent state carried from token ``t`` to
``t + 1`` crosses that cut, and so does the convolution's ``conv_kernel - 1`` token halo; neither is
communicated. ``runtimes/parallel.py::_refuse_context_parallel_rows`` refuses a GDN row before the
sharder ever reaches it, and that refusal is this component's, because the reason is a property of
this kind and of nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..common.linear import packed_view, split_columns
from ..common.vocabulary import torch_dtype
from ..schema import Placement, SequenceContext, ShardAxis, StateSpec, col, replicated, row
from . import _resolve, _seams
from ._slots import ResolvedOp, Unbound
from .component import Component, PlacementError

#: Family policy, not an argument: every projection, gate row and gamma of this kind is held bf16.
#: Three of them differ from the HF checkpoint and the loader's value transform bridges the gap --
#: ``A_log`` is fp32 upstream (the production trainer holds it bf16 and syncs THAT value to the
#: engine, so bf16 is the production semantics and the kernel upcasts in fp32), ``dt_bias`` is bf16
#: on both sides, and ``out_norm`` is a ones-centred fp32 gamma upstream held here ZERO-CENTRED as
#: ``gamma - 1``. Reproduced from ``common/vocabulary.py``, never re-derived.
HELD_DTYPE = "bf16"

#: The gated-output-norm conventions this kind admits. ``gated_rms_zero_centered`` holds
#: ``gamma - 1``; ``gated_rms`` holds gamma itself. It is the weights' identity -- the +-1 mapping
#: ``check_convention`` guards -- so it is a constructor input, and at placement it SELECTS the
#: implementation whose own declaration states it (``ops/norms/reference.py::NORM_CONVENTIONS``), by
#: the same mechanism and the same call as every other norm site.
OUT_NORMS = ("gated_rms_zero_centered", "gated_rms")

#: The ops the core computes IN-KERNEL at every site, on both hosts. The delta rule reads l2-normed
#: q/k and applies its own gating, and no shipped binding exposes either as a separate callable, so
#: a core that does not claim them would leave two ops with no owner anywhere in the composition.
CORE_FUSED_OPS = ("gdn.l2norm", "gdn.gating")


class GDN(Component):
    """Gated delta-net linear mixer over a packed (thd) batch.

    Parameters are the kind's logical sub-tensors, registered at GLOBAL shape on ``device``:
    ``q, k, v, z, beta, alpha, conv_w, A_log, dt_bias, out_norm, o``. That order is the checkpoint
    vocabulary's order, and the inspection walk reads it straight off ``named_parameters()``.

    Construction resolves nothing, imports no kernel and touches no device: everything that is a
    function of the placement, the arch or the side happens in ``apply_placement``.

    Args:
        hidden: the residual width the in projection reads and the out projection writes.
        key_heads: the q/k head count. The delta rule's memory is keyed by these.
        value_heads: the v/z head count; a whole multiple of ``key_heads``, which the core realizes
            by repeating each key head ``value_heads // key_heads`` times.
        key_head_dim: the per-key-head width.
        value_head_dim: the per-value-head width.
        conv_kernel: the causal depthwise filter width over the ``q | k | v`` channel concat. It is
            also the token halo a context-parallel cut would have to carry, which is half the reason
            ``cp > 1`` is refused.
        out_norm: how the gated out-norm gamma is HELD. See :data:`OUT_NORMS`.
        eps: the gated out-norm epsilon, inside the square root; part of the rounding schedule.
        device: ``"meta"`` by default. Construction allocates no bytes.

    There is deliberately no ``chunk_size``: see the module docstring.
    """

    #: ``{slot: op id}``. ``conv`` is filled only when the core does NOT compute the convolution
    #: itself -- an engine core that reads the paged conv state absorbs it, a trainer core does not
    #: -- and that is settled per SITE, from the resolution's own ``owns``, never declared here.
    SLOT_OPS = MappingProxyType(
        {
            "mm": "mm",
            "conv": "conv.short",
            "core": "gdn.core",
            "out_norm": "norms.gated_out",
            "row_parallel": "collectives.row_parallel",
            "tp_copy": "collectives.tp_copy",
        }
    )
    SLOTS = tuple(SLOT_OPS)

    #: The name the packed ``q|k|v|z|beta|alpha`` operand is REGISTERED under (non-persistent buffer).
    packed_proj_name = "in_proj_packed"

    def __init__(
        self,
        *,
        hidden: int,
        key_heads: int,
        value_heads: int,
        key_head_dim: int,
        value_head_dim: int,
        conv_kernel: int,
        out_norm: str = "gated_rms_zero_centered",
        eps: float = 1e-6,
        device: torch.device | str = "meta",
    ) -> None:
        sizes = (hidden, key_heads, value_heads, key_head_dim, value_head_dim, conv_kernel)
        if min(sizes) < 1:
            raise ValueError(
                f"GDN: hidden/key_heads/value_heads/key_head_dim/value_head_dim/conv_kernel must be >= 1, "
                f"got {sizes}"
            )
        if value_heads % key_heads:
            raise ValueError(f"GDN: {value_heads} value heads is not a whole multiple of {key_heads} key heads")
        if out_norm not in OUT_NORMS:
            raise ValueError(f"GDN: out_norm must be one of {OUT_NORMS}, got {out_norm!r}")
        super().__init__()
        self.hidden, self.key_heads, self.value_heads = hidden, key_heads, value_heads
        self.key_head_dim, self.value_head_dim, self.conv_kernel = key_head_dim, value_head_dim, conv_kernel
        self.eps = float(eps)
        # The convention cannot be `self.out_norm`: that name belongs to the gamma PARAMETER, which
        # is what the forward hands the kernel. The suffix says which of the two a reader has.
        self.out_norm_convention = out_norm
        # Local ACTIVATION geometry; the globals until apply_placement narrows them.
        self.key_heads_local, self.value_heads_local = key_heads, value_heads
        self.key_dim_local, self.value_dim_local = self.key_dim, self.value_dim

        dtype, kd, vd = torch_dtype(HELD_DTYPE), self.key_dim, self.value_dim
        shapes: tuple[tuple[str, tuple[int, ...]], ...] = (
            ("q", (kd, hidden)),
            ("k", (kd, hidden)),
            ("v", (vd, hidden)),
            ("z", (vd, hidden)),
            ("beta", (value_heads, hidden)),
            ("alpha", (value_heads, hidden)),
            ("conv_w", (2 * kd + vd, 1, conv_kernel)),
            ("A_log", (value_heads,)),
            ("dt_bias", (value_heads,)),
            ("out_norm", (value_head_dim,)),
            ("o", (hidden, vd)),
        )
        for role, shape in shapes:
            self.register_parameter(role, nn.Parameter(torch.empty(shape, dtype=dtype, device=device)))

        #: The free-alias hook for the fused in-projection operand. ``None`` until a build path calls
        #: ``ops/mm/packed_proj.attach``; ``None`` from the hook means "fall back to ``packed_view``".
        self.packed_proj: Callable[[], torch.Tensor | None] | None = None

    @property
    def key_dim(self) -> int:
        """The GLOBAL q/k channel width. The local one is ``key_dim_local``."""
        return self.key_heads * self.key_head_dim

    @property
    def value_dim(self) -> int:
        """The GLOBAL v/z channel width. The local one is ``value_dim_local``."""
        return self.value_heads * self.value_head_dim

    # -- declarations -----------------------------------------------------------------------------

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """The shard declaration of each parameter -- key heads for q/k, value heads for everything
        the recurrence indexes by, the contracted dim for ``o``, and a TP-SUMMED replica for the
        per-value-head out-norm gamma.

        ``conv_w`` is the one that cannot be stated as a single unit count: its channel axis is the
        ``q | k | v`` concat, q and k counting KEY heads and v counting VALUE heads, so it declares
        three segments and ``shard_plan`` shards each by its own granule. One uniform column split
        would cut two of the three boundaries in the wrong place and still produce numbers.

        ``sum_over_tp`` on the gamma is not a reduction preference: ``out_norm`` is replicated across
        the TP group but APPLIED per sharded value head, so every rank computes a partial weight
        gradient over its own heads and the grads carry a sum over the group.
        """
        hk, hv = self.key_heads, self.value_heads
        colk, colv = col(units=hk), col(units=hv)
        return {
            "q": colk,
            "k": colk,
            "v": colv,
            "z": colv,
            "beta": colv,
            "alpha": colv,
            "conv_w": col(segments=((self.key_dim, hk), (self.key_dim, hk), (self.value_dim, hv))),
            "A_log": colv,
            "dt_bias": colv,
            "out_norm": replicated(reduce="sum_over_tp"),
            "o": row(),
        }

    def state_specs(self) -> tuple[StateSpec, ...]:
        """The cpr per-request state of one GDN row.

        FOUR specs: the conv tail of each of the three ``q | k | v`` channel segments -- separate
        declarations because the segments have different head counts and are sharded separately --
        plus the fp32 recurrent state. ``reuse="align"``: a resume point must be a chunk boundary,
        which is what makes the engine's resumed forward traverse the trainer's chunk grid.
        """
        hk, hv, dk, dv, w = (
            self.key_heads,
            self.value_heads,
            self.key_head_dim,
            self.value_head_dim,
            self.conv_kernel,
        )
        colk, colv = col(units=hk), col(units=hv)
        return (
            StateSpec("conv_q", (hk, dk, w), "bf16", "per_request", "align", shard=colk),
            StateSpec("conv_k", (hk, dk, w), "bf16", "per_request", "align", shard=colk),
            StateSpec("conv_v", (hv, dv, w), "bf16", "per_request", "align", shard=colv),
            StateSpec("ssm", (hv, dk, dv), "fp32", "per_request", "align", shard=colv),
        )

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "gdn",
            "hidden": self.hidden,
            "key_heads": self.key_heads,
            "value_heads": self.value_heads,
            "key_head_dim": self.key_head_dim,
            "value_head_dim": self.value_head_dim,
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "conv_kernel": self.conv_kernel,
            "out_norm": self.out_norm_convention,
            "eps": self.eps,
            "held_dtype": HELD_DTYPE,
        }

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        site = self.site
        self._refuse_context_parallel(placement)
        self._set_local_dims(placement)

        # Placement movement, from the Placement this component receives once. There is no gather
        # seam: see _set_local_dims for what that costs a trainer.
        self.slots.tp_copy = _seams.tp_copy(placement, site=site)
        self.slots.row_parallel = _seams.row_parallel(placement, site=site)

        # Stateless arithmetic, through the family facades. Arch selection happens HERE.
        self.slots.mm = _resolve.resolve("mm", site=f"{site}.in_proj")
        self.slots.out_norm = _resolve.resolve(
            "norms.gated_out",
            site=f"{site}.out_norm",
            inputs={"eps": self.eps},
            convention=self.out_norm_convention,
            # The out-norm normalizes over ONE value head, so the width the norm family has to
            # admit is the value head's, not the row's output width. It is a fact and not an
            # input: see ``isoexec.nn._resolve.resolve``.
            facts={"width": self.value_head_dim},
        )

        # Engine state. The cpr core reads the host's state pool -- the recurrent state AND the conv
        # window -- which are objects this component must never see, so the slot stays unbound and
        # the adapter's attach_core fills it. Whether the conv is a stage of its own is the attached
        # core's statement about itself, so `conv` waits on the same verb.
        if placement.side == "engine":
            self.slots.declare_unbound("core", "the engine adapter calls attach_core with its cache-aware core")
            self.slots.declare_unbound(
                "conv",
                "attach_core settles it: a core that reads the paged conv window computes conv.short "
                "in-kernel and owns it, and otherwise attach_core fills this slot",
            )
        else:
            self._resolve_core(site)

    def _refuse_context_parallel(self, placement: Placement) -> None:
        """Refuse ``cp > 1``. See the module docstring; this is ``_refuse_context_parallel_rows``.

        It lives on the component rather than in a fold over the layer table because the reason is a
        property of this kind: a CP cut severs the token-to-token recurrence and the conv halo, and
        nothing on either side of the cut communicates them. The refusal names the site instead of
        the row index, which is the same information under the name the walk already has.
        """
        cp = placement.cp.size
        if cp > 1:
            raise PlacementError(
                f"{self.site}: context parallelism (cp={cp}) is admitted for dense softmax-attention "
                f"models only: this row is GDN (recurrent state and conv halo cross the CP cut)"
            )

    def _set_local_dims(self, placement: Placement) -> None:
        """Derive this rank's ACTIVATION head counts and channel widths.

        ``below_units="replicate"`` arithmetic, the same call ``_set_local_dims`` makes in the
        sharder: at or below the granule a rank holds ONE whole head, above it ``heads // tp``.

        The trainer half is the part that is not shared with softmax attention. Attention below its
        kv granule SPLITS the weight and reassembles whole heads with ``kv_gather``; GDN has no
        gather seam, so there is no way to put a head back together, and ``below_units_policy`` sends
        a trainer plan below the granule to ``refuse`` rather than to ``split``. That refusal fires
        in ``shard_plan`` today, before this arithmetic runs -- which is why the sharder can use the
        replicate form unconditionally and this component cannot. It refuses here instead, so the
        component's answer is never the one ``shard_plan`` was about to reject.
        """
        tp, side = placement.tp.size, placement.side
        hk = self._local_units("key", self.key_heads, tp, side)
        hv = self._local_units("value", self.value_heads, tp, side)
        if hv % hk:
            raise PlacementError(f"{self.site}: local value heads {hv} not a multiple of local key heads {hk}")
        self.key_heads_local, self.value_heads_local = hk, hv
        self.key_dim_local, self.value_dim_local = hk * self.key_head_dim, hv * self.value_head_dim

    def _local_units(self, role: str, units: int, tp: int, side: str) -> int:
        if tp <= units:
            if units % tp:
                raise PlacementError(f"{self.site}: {units} {role} heads do not divide tp={tp}")
            return units // tp
        if tp % units:
            raise PlacementError(f"{self.site}: tp={tp} is not a multiple of the {units} declared {role} heads")
        if side == "trainer":
            raise PlacementError(
                f"{self.site}: tp={tp} is below the {units} {role} heads of a GDN row, and a GDN row has no "
                f"gather seam -- there is nothing that could reassemble a head split across "
                f"{tp // units} ranks, and replicating the weight would leave those ranks each holding a "
                f"different partial gradient for the same bytes, reduced nowhere. Refusing rather than "
                f"planning a split whose activation geometry no seam restores"
            )
        return 1  # an engine holds no gradients: tp // units ranks replicate the same whole head

    # -- the core, and what it owns ---------------------------------------------------------------

    def _resolve_core(self, site: str) -> None:
        """Fill the trainer's ``core`` slot and settle what it leaves for ``conv``.

        Ownership is read off the resolution, per site. The trainer's core folds the q/k l2 norm and
        the gating in-kernel and leaves the convolution a stage of its own; the engine's core also
        absorbs the convolution, because it is the thing holding the paged conv window. That is one
        statement about one bound callable at one site, which is what ``OpBinding.owns`` and
        :attr:`ResolvedOp.ops` say. It is deliberately NOT a property of the declaration: a
        per-component ``subsumes`` would have to be true of both hosts at once, and it is not.
        """
        op = self.slots.op_of("core")
        resolved = _resolve.resolve(op, site=f"{site}.core")
        # The ownership statement travels with the RESOLUTION, and each arm states it from its own
        # authority: ``OpBinding.owns`` in ``ops/reference.py`` on a non-accelerator host, the
        # kernel package's own ``_OWNED`` on an accelerator. Neither is derived from the other, and
        # a core that claimed to own nothing is refused two lines below rather than assumed.
        # ``ResolvedOp.owns`` states the whole set, this callable's own op id included, because
        # ``fn.owns`` -- what the identity report reads -- lists every op the stage computes.
        owns = dict(resolved.owns) or {op: resolved.impl}
        stage = self._core_stage(resolved.fn)
        stage.owns = owns
        self._refuse_unowned_stages(owns)
        # No inputs: every operand of the delta rule is a tensor the forward hands it, and the one
        # scalar it has -- the chunk length -- is the kernel's pin. An empty record is the statement.
        self.slots.core = ResolvedOp(resolved.op, resolved.impl, resolved.version, resolved.provider, {}, stage)
        self._settle_conv(site, owns)

    @staticmethod
    def _core_stage(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """The core, under this tier's call convention: no chunk length in the argument list.

        The incumbent passes ``GDN.chunk_size`` as a ninth positional argument, and what the
        callables behind it do with that argument says what it was worth: ``ref_gdn_core`` deletes
        it unread, and ``ops/gdn/__init__.py::gdn_core`` uses it only to REFUSE when it differs from
        ``fla_chunk_size()`` -- which is the whole value of a second copy, catching the case where
        it disagrees with the first. With the model-side copy gone there is one value, held by the
        callable that uses it, and this tier has nothing to hand over. The shim therefore passes
        ``None`` rather than a number it would have had to invent, so a kernel that did read the
        argument fails at the call instead of running on a fabricated chunk length.
        """

        def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens):
            return fn(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, None)

        return core

    def _refuse_unowned_stages(self, owns: Mapping[str, str]) -> None:
        missing = [op for op in CORE_FUSED_OPS if op not in owns]
        if missing:
            raise PlacementError(
                f"{self.site}.core: {owns.get(self.slots.op_of('core'), '?')!r} does not claim {missing}; "
                f"the GDN core normalizes and gates IN-KERNEL, so a core that does not own those op ids "
                f"leaves them with no owner in the composition and nothing to compare against the peer"
            )

    def _settle_conv(self, site: str, owns: Mapping[str, str]) -> None:
        """Bind the convolution, or record that the core computes it."""
        op = self.slots.op_of("conv")
        if op in owns:
            self.slots.declare_unbound(
                "conv", f"nothing does: the {owns[op]} core reads the paged conv window and computes {op} in-kernel"
            )
        else:
            # Reached on a trainer, and on an engine whose core does not absorb the convolution.
            # The second is a resolution at ATTACH time rather than at placement, which is the only
            # moment an attached core can have said what it computes.
            self.slots.conv = _resolve.resolve(op, site=f"{site}.conv")

    def attach_core(self, resolved: ResolvedOp) -> None:
        """The adapter's ONE injection point: a state-bearing ``gdn.core``.

        Takes a :class:`~isoexec.nn._slots.ResolvedOp` rather than a bare callable so that the
        engine's kernel arrives WITH its provenance and shows up in the identity report as the vLLM
        or SGLang binding it is. Refuses a core that is already filled: a trainer's core is resolved
        at placement, and overwriting it would be a silent kernel swap on a gradient path.

        This is also where the convolution is settled on an engine, because the attached core is the
        first thing that can say whether it reads the paged conv window. A core for another op id is
        refused by the SLOT (``_slots.OpSlots``), which is where that contract belongs.
        """
        self.require_placed("attach_core")
        if "core" not in self.slots.unfilled():
            raise PlacementError(
                f"{self.site}.core is already filled by {self.slots.resolved()['core'].provider}; "
                f"attach_core fills an unbound core, it does not replace a resolved one"
            )
        owns = dict(resolved.owns)
        self._refuse_unowned_stages(owns)
        self.slots.core = resolved
        self._settle_conv(self.site, owns)

    # -- forward ----------------------------------------------------------------------------------

    def forward(self, x: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        xc = self.slots.tp_copy(x)
        # The token count the mixer works on is the seam's OUTPUT: under sequence parallelism the
        # input is this rank's chunk and tp_copy is the sequence all-gather.
        T = xc.shape[0]
        hk, hv = self.key_heads_local, self.value_heads_local
        dk, dv = self.key_head_dim, self.value_head_dim
        kd, vd = self.key_dim_local, self.value_dim_local
        weights = self.packed_proj_members()
        w = self.packed_proj() if self.packed_proj is not None else None
        if w is None:  # no hook installed, or the alias could not be verified this forward
            w = packed_view(*weights)
        # ONE GEMM; the six operands are adjacent COLUMN VIEWS of its output, never copies.
        q, k, v, z, beta, alpha = split_columns(self.slots.mm(xc, w), weights)
        conv = self.slots.conv
        # The slot IS the ownership record: an Unbound conv means the core computes it in-kernel,
        # which _settle_conv established from the resolution rather than from the side.
        if not isinstance(conv, Unbound):
            qkv = conv(torch.cat([q, k, v], dim=-1), self.conv_w, seq.cu_seqlens)
            q = qkv[:, :kd].reshape(T, hk, dk)
            k = qkv[:, kd : 2 * kd].reshape(T, hk, dk)
            v = qkv[:, 2 * kd : 2 * kd + vd].reshape(T, hv, dv)
        else:  # the core owns the conv: q/k/v stay the adjacent column views of the one GEMM
            q, k, v = q.reshape(T, hk, dk), k.reshape(T, hk, dk), v.reshape(T, hv, dv)
        o = self.slots.core(q, k, v, alpha, beta, self.A_log, self.dt_bias, seq.cu_seqlens)
        y = self.slots.out_norm(o, z.reshape(T, hv, dv), self.out_norm, self.eps)
        return self.slots.row_parallel(y, self.o)

    # -- the packed-projection hook (duck-typed; see ops/mm/packed_proj.py) ------------------------

    def packed_proj_roles(self) -> tuple[str, ...]:
        """The in_proj members, in the order ``packed_view`` concatenates them."""
        return ("q", "k", "v", "z", "beta", "alpha")

    def packed_proj_members(self) -> tuple[torch.Tensor, ...]:
        """The live parameters those roles name, read per call rather than cached: DDP may re-map
        ``param.data`` after wrap, so a module reads the parameter at the moment it uses it (A41)."""
        return tuple(getattr(self, role) for role in self.packed_proj_roles())

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden}, key_heads={self.key_heads}, value_heads={self.value_heads}, "
            f"key_head_dim={self.key_head_dim}, value_head_dim={self.value_head_dim}, "
            f"conv_kernel={self.conv_kernel}, out_norm={self.out_norm_convention!r}"
        )


__all__ = ["CORE_FUSED_OPS", "GDN", "HELD_DTYPE", "OUT_NORMS"]
