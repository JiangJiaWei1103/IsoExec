"""``Attention``: softmax grouped-query attention, written out.

One forward, five stages -- the q/k/v/gate projections, the q/k norm and rotation as ONE stage, the
varlen core, the optional output gate, the row-parallel out projection -- and every one of them runs
a callable out of a slot. The module does not ask which kernel it got; it asks its slots, which
were filled once, at ``apply_placement``, and recorded what filled them.

The subtlety this component owns, and the sharder must not
==========================================================

At ``kv_heads < tp`` on a TRAINER the k/v WEIGHT is split below the head: decision 1 splits rather
than replicates, because ``tp // kv_heads`` ranks holding the same bytes would each compute a
different partial gradient for them with no reduction over that subgroup anywhere. So this rank's
k/v projection produces a FRACTION of a head -- and then ``kv_gather`` concatenates the fractions of
the ranks that share the head, so the activation the core sees is WHOLE heads.

The consequence is that local weight rows and local activation heads answer different questions:

    tp = 4, kv_heads = 2, trainer      k weight rows: (kv_heads * head_dim) / 4   -- half a head
                                       local kv heads: 1                          -- one whole head

Only this component knows both facts at once (its own ``kv_heads``, and the side that decides the
below-units policy), which is why the activation arithmetic lives here and the parameter-storage
arithmetic stays generic in the sharder. Getting it wrong is silent: TP > kv_heads keeps running and
computes attention over the wrong head geometry.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Any

import torch
from torch import nn

from ..core.linear import split_columns
from ..core.rope import ensure_rope_freqs, resolve_rope
from ..schema import Attn, Placement, SequenceContext, ShardAxis, StateSpec, col, replicated, row, torch_dtype
from . import _resolve, _seams
from ._slots import ResolvedOp
from .component import Component, PlacementError

#: Family policy, not an argument: every projection and gamma of this kind is held bf16.
HELD_DTYPE = "bf16"

#: The q/k norm conventions this kind admits, and the output-gate functions.
QK_NORMS = ("rms_zero_centered", None)
OUT_GATES = ("sigmoid", "swish", None)
ROPE_STYLES = ("neox", "interleaved")


class Attention(Component):
    """Softmax grouped-query attention over a packed (thd) batch.

    Parameters are the kind's logical sub-tensors, registered at GLOBAL shape on ``device``:
    ``q``, ``k``, ``v``, and then ``gate`` / ``q_bias, k_bias, v_bias`` / ``q_norm, k_norm`` when the
    configuration has them, and ``o`` last. That order is the checkpoint vocabulary's order, and the
    inspection walk reads it straight off ``named_parameters()``.

    Construction resolves nothing, imports no kernel and touches no device: everything that is a
    function of the placement, the arch or the side happens in ``apply_placement``.

    Args:
        hidden: the residual width the projections read and the out projection writes.
        heads: query heads.
        kv_heads: key/value heads; ``heads`` must be a whole multiple of it (grouped-query).
        head_dim: the per-head width. The softmax scale is ``1 / sqrt(head_dim)``.
        rope_theta: the rotary base. With ``rotary_fraction`` and ``rope_style`` it content-addresses
            the fp32 angle table, and all three hash into the config digest.
        rotary_fraction: the fraction of ``head_dim`` that rotates; the rest passes through.
        rope_style: ``"neox"`` (rotate halves) or ``"interleaved"`` (rotate adjacent pairs). DATA
            handed to the rope binding, never inferred from a shape.
        mrope_section: the three multimodal rope sections, summing to ``rotary_dim // 2``, or ``None``
            for text-only positions. Present iff the checkpoint declares multimodal rope.
        mrope_interleaved: the Qwen3.5 layout, where the height and width coordinates replace
            interleaved columns of the temporal table rather than following it.
        qkv_bias: whether the three projections carry a bias.
        qk_norm: how the per-head q/k gamma is HELD, or ``None`` for a row with no q/k norm. It is
            the weights' identity -- the +-1 mapping the loader applies and the kernel is checked
            against -- so it is an input here and not a flag on a block.
        eps: the q/k norm epsilon, inside the square root; part of the rounding schedule.
        out_gate: the gate applied to the attention output, or ``None`` for an ungated mixer.
        device: ``"meta"`` by default. Construction allocates no bytes.
    """

    #: ``{slot: op id}``. ``qk_norm`` is filled only when the norm is a SEPARATE op: a rope package
    #: whose kernel spans both halves owns the whole stage, and then the slot stays unbound, which
    #: is the ownership statement itself rather than a re-derivation of it out of digest metadata.
    SLOT_OPS = MappingProxyType(
        {
            "mm": "mm",
            "qk_norm": "norms.qk",
            "qk_rope": "rope.apply",
            "core": "attention.core.gqa",
            "gate": "attention.gate",
            "row_parallel": "collectives.row_parallel",
            "tp_copy": "collectives.tp_copy",
            "kv_gather": "collectives.all_gather",
            "cp_gather": "collectives.cp_gather",
        }
    )
    SLOTS = tuple(SLOT_OPS)

    #: THE KIND CP IS ADMITTED FOR, AND THE SEAM THAT EARNS THE ADMISSION. A dense row's attention is
    #: the one stage whose result is not a function of one token's row alone, so it is the one stage a
    #: context-parallel cut has to put a collective in front of. ``Seams.cp_attention`` installs it --
    #: ``collectives.cp_gather``/``all_gather_unzigzag_fwd_sum_rs_bwd``, declared in
    #: ``ops/collectives/spec.py`` -- and it gathers every CP rank's tokens into the global packed
    #: stream, runs the unmodified core over the whole sequence, and keeps this rank's rows, so that
    #: cp>1 and cp=1 evaluate the identical attention row (``CP_LAYOUT``). The record is what makes
    #: the statement checkable: at cp=2 this site resolves a ``collectives.cp_gather`` the cp=1 peer
    #: does not, where before the refusal landed a cp=2 row resolved byte-identically to a cp=1 one.
    #:
    #: Nothing else in the row needs a form of its own. The projections, the norms, the rotation and
    #: the out projection are each a function of one token's row, and the token count the per-head
    #: views are built from is this rank's LOCAL count on both sides of the seam -- the wrapper
    #: gathers inside itself and hands back the owned rows. What the seam does need from the host is
    #: a ``SequenceContext`` whose ``cu_seqlens`` are the GLOBAL packed boundaries and whose
    #: ``positions`` are each local token's position inside its own sequence
    #: (``runtimes/megatron/host.py::_context_parallel_sequence_context``).
    CONTEXT_PARALLEL = (
        "collectives.cp_gather in front of the core: it gathers every CP rank's tokens into the global "
        "packed stream, keeps this rank's output rows, and the adjoint sums the two contributors"
    )

    #: The name the packed ``q|k|v|gate`` operand is REGISTERED under (non-persistent buffer).
    packed_proj_name = "qkv_packed"

    def __init__(
        self,
        *,
        hidden: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        rope_theta: float,
        rotary_fraction: float = 1.0,
        rope_style: str = "neox",
        mrope_section: tuple[int, ...] | None = None,
        mrope_interleaved: bool = False,
        qkv_bias: bool = False,
        qk_norm: str | None = "rms_zero_centered",
        eps: float = 1e-6,
        out_gate: str | None = "sigmoid",
        device: torch.device | str = "meta",
    ) -> None:
        if min(hidden, heads, kv_heads, head_dim) < 1:
            raise ValueError(
                f"Attention: hidden/heads/kv_heads/head_dim must be >= 1, "
                f"got {(hidden, heads, kv_heads, head_dim)}"
            )
        if heads % kv_heads:
            raise ValueError(f"Attention: {heads} query heads is not a whole multiple of {kv_heads} kv heads")
        if qk_norm not in QK_NORMS:
            raise ValueError(f"Attention: qk_norm must be one of {QK_NORMS}, got {qk_norm!r}")
        if out_gate not in OUT_GATES:
            raise ValueError(f"Attention: out_gate must be one of {OUT_GATES}, got {out_gate!r}")
        if rope_style not in ROPE_STYLES:
            raise ValueError(f"Attention: rope_style must be one of {ROPE_STYLES}, got {rope_style!r}")
        super().__init__()
        self.hidden, self.heads, self.kv_heads, self.head_dim = hidden, heads, kv_heads, head_dim
        self.rope_theta, self.rotary_fraction, self.rope_style = float(rope_theta), float(rotary_fraction), rope_style
        self.mrope_section, self.mrope_interleaved = mrope_section, bool(mrope_interleaved)
        self.qkv_bias, self.qk_norm, self.out_gate = bool(qkv_bias), qk_norm, out_gate
        self.eps, self.scale = float(eps), 1.0 / math.sqrt(head_dim)
        # Local ACTIVATION geometry; the globals until apply_placement narrows them.
        self.heads_local, self.kv_heads_local = heads, kv_heads

        dtype, q_dim, kv_dim = torch_dtype(HELD_DTYPE), heads * head_dim, kv_heads * head_dim
        shapes: list[tuple[str, tuple[int, ...]]] = [
            ("q", (q_dim, hidden)),
            ("k", (kv_dim, hidden)),
            ("v", (kv_dim, hidden)),
        ]
        if out_gate is not None:
            shapes.append(("gate", (q_dim, hidden)))
        if qkv_bias:
            shapes += [("q_bias", (q_dim,)), ("k_bias", (kv_dim,)), ("v_bias", (kv_dim,))]
        if qk_norm is not None:
            shapes += [("q_norm", (head_dim,)), ("k_norm", (head_dim,))]
        shapes.append(("o", (hidden, q_dim)))
        for role, shape in shapes:
            self.register_parameter(role, nn.Parameter(torch.empty(shape, dtype=dtype, device=device)))
        if out_gate is None:
            self.gate = None
        if qk_norm is None:  # the stage takes the weights per call; absent means "no norm"
            self.q_norm = self.k_norm = None

        # The angle table is a pure function of (rope_theta, rotary_dim, style, mrope), carries no
        # state and is content-addressed by those fields. It is derived through the schema row
        # ``resolve_rope`` takes so that the MRoPE column selection -- the subtle half -- has one
        # implementation. The row is built HERE from this component's own fields and never escapes:
        # it is an argument to one pure function, not a second copy of the configuration.
        self._rotary = resolve_rope(
            Attn(
                num_q_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                rope_theta=self.rope_theta,
                partial_rotary=self.rotary_fraction,
                rope_style=rope_style,
                mrope_section=mrope_section,
                mrope_interleaved=self.mrope_interleaved,
                qk_norm=qk_norm,
                qkv_bias=self.qkv_bias,
                out_gate=out_gate,
            )
        )
        #: The free-alias hook for the fused q|k|v|gate operand. ``None`` until a build path calls
        #: ``ops/mm/packed_proj.attach``; ``None`` from the hook means "four separate GEMMs".
        self.packed_proj: Callable[[], torch.Tensor | None] | None = None

    # -- declarations -----------------------------------------------------------------------------

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """The shard declaration of each parameter -- heads for q, kv heads for k/v, the contracted
        dim for ``o``, and a TP-SUMMED replica for the per-head q/k gammas.

        ``sum_over_tp`` on the gammas is not a reduction preference: a per-head gamma is replicated
        across the TP group but APPLIED per sharded unit, so every rank computes a partial weight
        gradient over its own heads and the grads carry a sum over the group.
        """
        axes: dict[str, ShardAxis] = {"q": col(), "k": col(units=self.kv_heads), "v": col(units=self.kv_heads)}
        if self.out_gate is not None:
            axes["gate"] = col()
        if self.qkv_bias:
            axes["q_bias"] = col()
            axes["k_bias"] = col(units=self.kv_heads)
            axes["v_bias"] = col(units=self.kv_heads)
        if self.qk_norm is not None:
            axes["q_norm"] = replicated(reduce="sum_over_tp")
            axes["k_norm"] = replicated(reduce="sum_over_tp")
        axes["o"] = row()
        return axes

    def state_specs(self) -> tuple[StateSpec, ...]:
        """The paged KV of one softmax-GQA row.

        ONE spec: the key and the value entry have the same ``(kv heads, head dim)`` geometry on
        every shipped model, and vLLM's ``FullAttentionSpec`` is one page shape, so a second
        declaration could only ever restate the first.
        """
        return (
            StateSpec(
                "kv",
                (self.kv_heads, self.head_dim),
                HELD_DTYPE,
                "per_token",
                "all",
                shard=col(units=self.kv_heads),
            ),
        )

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "attn",
            "hidden": self.hidden,
            "heads": self.heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "rope_theta": self.rope_theta,
            "rotary_fraction": self.rotary_fraction,
            "rotary_dim": self._rotary.rotary_dim,
            "rope_style": self.rope_style,
            "mrope_section": self.mrope_section,
            "mrope_interleaved": self.mrope_interleaved,
            "qkv_bias": self.qkv_bias,
            "qk_norm": self.qk_norm,
            "eps": self.eps,
            "out_gate": self.out_gate,
            "held_dtype": HELD_DTYPE,
        }

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        site = self.site
        self._set_local_dims(placement)

        # Placement movement, from the Placement this component receives once.
        seams = self.seams
        self.slots.tp_copy = seams.tp_copy()
        self.slots.kv_gather = seams.kv_gather(kv_heads=self.kv_heads)

        # Stateless arithmetic, through the family facades. Arch selection happens HERE.
        mm = _resolve.resolve("mm", site=f"{site}.qkv_proj")
        self.slots.mm = mm
        # Not a function of tp: the o_proj K-reduction is the placement's leaf plan at every degree.
        self.slots.row_parallel = seams.row_parallel()
        if self.out_gate is not None:
            # ``gate`` is both: the two gate impls are different functions, so the kind SELECTS,
            # and it is a decision the peer must have made the same way, so it is recorded too.
            self.slots.gate = _resolve.resolve(
                "attention.gate",
                site=f"{site}.out_gate",
                inputs={"gate": self.out_gate},
                facts={"gate": self.out_gate},
            )
        else:
            self.slots.declare_unbound("gate", "nothing does: this row has no output gate")
        self._resolve_qk_rope(site)

        # Engine state. The paged core reads the host's KV cache, an object this component must
        # never see, so the slot stays unbound and the adapter's attach_core fills it.
        core = None
        if placement.side == "engine":
            self.slots.declare_unbound("core", "the engine adapter calls attach_core with its cache-aware core")
        else:
            core = _resolve.resolve(
                "attention.core.gqa", site=f"{site}.core", inputs={"scale": self.scale, "head_dim": self.head_dim}
            )
        # The context-parallel seam LAST, because it is a function of the core this side resolved:
        # the gather and the core that performs it are one statement, so one call states both. At
        # cp=1 the gather is the recorded identity and the core comes back untouched.
        self.slots.cp_gather, core = seams.cp_attention(core)
        if core is not None:
            self.slots.core = core

    def _set_local_dims(self, placement: Placement) -> None:
        """Derive this rank's ACTIVATION head counts. See the module docstring for why it is here."""
        tp = placement.tp.size
        if self.heads % tp:
            raise PlacementError(f"{self.site}: {self.heads} query heads do not divide tp={tp}")
        heads_local = self.heads // tp
        if tp <= self.kv_heads:
            if self.kv_heads % tp:
                raise PlacementError(f"{self.site}: {self.kv_heads} kv heads do not divide tp={tp}")
            kv_local = self.kv_heads // tp
        else:
            # Below the unit granule: whatever a side does with the WEIGHT rows, the number of whole
            # kv heads this rank consumes is one -- a trainer splits and `kv_gather` puts the head
            # back together, an engine replicates the head outright.
            if tp % self.kv_heads:
                raise PlacementError(f"{self.site}: tp={tp} is not a multiple of the {self.kv_heads} declared kv heads")
            kv_local = 1
        if heads_local % kv_local:
            raise PlacementError(
                f"{self.site}: local q heads {heads_local} not a multiple of local kv heads {kv_local}"
            )
        self.heads_local, self.kv_heads_local = heads_local, kv_local

    def _resolve_qk_rope(self, site: str) -> None:
        """Fill the ``qk_rope`` stage -- the q/k norm and the rotation as ONE callable.

        Whether that is a single fused kernel or the two ops composed is the rope family's business,
        and the mixer runs the stage without asking which it got. A rope package whose kernel spans
        both halves takes ``rope.apply`` off the family's surface, so "does the family serve
        ``rope.apply``" IS the ownership question -- and it is answered from the AUTHORITY, which is
        the resolution of ``norms.qk``: a fused kernel says so by listing ``rope.apply`` among the
        ops it owns, which is the same statement ``rope_sm90/integration.bind`` makes on a host
        table by installing the fused entry and removing the standalone rotation.

        So the norm is resolved FIRST. On a non-accelerator host its reference binding owns nothing
        and the rotation is resolved beside it; on an arch whose rope seam ships the fused recipe it
        owns the rotation and there is none to resolve. The ``qk_norm`` SLOT is then deliberately
        left unfilled with a settled verb, because the norm is no longer a stage of its own -- which
        is exactly the shape ``checks/execution.records_from_tree`` reads as "one owner, named
        once", against a table that binds ``norms.qk`` and does not bind ``rope.apply``.
        """
        norm = None
        if self.qk_norm is None:
            self.slots.declare_unbound("qk_norm", "nothing does: this row has no q/k norm")
        else:
            norm = _resolve.resolve(
                "norms.qk", site=f"{site}.qk_norm", inputs={"eps": self.eps}, convention=self.qk_norm
            )
            if "rope.apply" in norm.owns:
                self._fused_qk_rope(norm)
                return
            self.slots.qk_norm = norm
        norm_fn = None if norm is None else self.slots.qk_norm
        rope = _resolve.resolve(
            "rope.apply",
            site=f"{site}.positional",
            inputs={"style": self._rotary.style, "rotary_dim": self._rotary.rotary_dim, "theta": self._rotary.theta},
            # The rope constants are inputs AND facts: a table-driven rope kernel builds its cos/sin
            # table from them at resolution, so the family needs them to choose. ``qk_norm`` is a
            # fact alone -- it is how the family knows whether its fused kernel had anything to fuse.
            facts={
                "style": self._rotary.style,
                "rotary_dim": self._rotary.rotary_dim,
                "theta": self._rotary.theta,
                "mrope_section": self.mrope_section,
                "mrope_interleaved": self.mrope_interleaved,
                "qk_norm": self.qk_norm,
            },
        )
        rotary, rope_fn = self._rotary, rope.fn
        # A positions-only binding reads seq.positions and ignores precomputed angles; asking for
        # them anyway would build the per-forward table for a kernel that never looks at it.
        positions_only = bool(getattr(rope_fn, "positions_only", False))

        def stage(q, k, wq, wk, eps, seq):
            if norm_fn is not None:
                q = norm_fn(q, wq, eps)
                k = norm_fn(k, wk, eps)
            angles = None if positions_only else ensure_rope_freqs(seq, rotary)
            return rope_fn(q, k, angles, style=rotary.style, rotary_dim=rotary.rotary_dim, seq=seq)

        # Each op this one callable computes, mapped to the impl that computes it. Fused or
        # composed, the stage says which kernel produced which op's bits -- the same statement a
        # table binding makes with `OpBinding.owns`, and `ResolvedOp.ops` reads the keys.
        stage.owns = {"rope.apply": rope.impl}
        if norm is not None:
            stage.owns["norms.qk"] = norm.impl
        self.slots.qk_rope = ResolvedOp(rope.op, rope.impl, rope.version, rope.provider, rope.inputs, stage)

    def _fused_qk_rope(self, norm: ResolvedOp) -> None:
        """The stage when ONE kernel normalizes q and k and rotates them (``rope_sm90`` on sm90).

        The resolution's op id is ``norms.qk`` and it OWNS ``rope.apply``, which is what the host
        table states too, so the two views fold to the same two records: one owner carrying the
        norm's ``eps`` and ``convention``, and one owned record for the rotation naming the same
        impl. The ``qk_norm`` slot stays unfilled on purpose -- the norm is not a stage of its own
        here, and a slot filled with half of a fused kernel would be a second owner for one op.

        ``spec`` is the narrow carrier the kernel reads its MRoPE layout off. It is built from this
        component's own two values rather than handed ``self``, so the stage closes over data and
        not over the module that holds it.
        """
        fused, rotary = norm.fn, self._rotary
        spec = SimpleNamespace(mrope_section=self.mrope_section, mrope_interleaved=self.mrope_interleaved)

        def stage(q, k, wq, wk, eps, seq):
            return fused(q, k, wq, wk, eps, seq=seq, rotary=rotary, spec=spec)

        stage.owns = dict(norm.owns)
        self.slots.declare_unbound(
            "qk_norm",
            f"nothing does: the {norm.impl} kernel normalizes q and k and rotates them in one stage, "
            f"so the q/k norm has no binding of its own and the stage owns both op ids",
        )
        self.slots.qk_rope = ResolvedOp(norm.op, norm.impl, norm.version, norm.provider, norm.inputs, stage)

    def attach_core(self, resolved: ResolvedOp) -> None:
        """The adapter's ONE injection point: a cache-aware ``attention.core.gqa``.

        Takes a :class:`~isoexec.nn._slots.ResolvedOp` rather than a bare callable so that the
        engine's kernel arrives WITH its provenance and shows up in the identity report as the vLLM
        or SGLang binding it is. Refuses a core that is already filled: a trainer's core is resolved
        at placement, and overwriting it would be a silent kernel swap on a gradient path. A core
        for another op id is refused by the SLOT (``_slots.OpSlots``), which is where that contract
        belongs -- every injection point writes through it, and a copy here was a second statement
        of one rule.
        """
        self.require_placed("attach_core")
        if "core" not in self.slots.unfilled():
            raise PlacementError(
                f"{self.site}.core is already filled by {self.slots.resolved()['core'].provider}; "
                f"attach_core fills an unbound core, it does not replace a resolved one"
            )
        self.slots.core = resolved

    # -- forward ----------------------------------------------------------------------------------

    def forward(self, x: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        hq, hk, d = self.heads_local, self.kv_heads_local, self.head_dim
        kv_gather, mm = self.slots.kv_gather, self.slots.mm
        xc = self.slots.tp_copy(x)
        # The token count the mixer works on is the seam's OUTPUT: under sequence parallelism the
        # input is this rank's chunk and tp_copy is the sequence all-gather.
        T = xc.shape[0]
        w = self.packed_proj() if self.packed_proj is not None else None
        if w is None:  # no hook installed, a kv_gather seam, or the alias could not be verified
            q = mm(xc, self.q).view(T, hq, d)
            k = kv_gather(mm(xc, self.k)).view(T, hk, d)
            v = kv_gather(mm(xc, self.v)).view(T, hk, d)
            gate = mm(xc, self.gate).view(T, hq, d) if self.gate is not None else None
        else:  # ONE GEMM; q/k/v/gate are adjacent COLUMN VIEWS of its output, never copies
            parts = split_columns(mm(xc, w), self.packed_proj_members())
            q, k, v = parts[0].view(T, hq, d), parts[1].view(T, hk, d), parts[2].view(T, hk, d)
            gate = parts[3].view(T, hq, d) if self.gate is not None else None
        if self.qkv_bias:
            q = q + self.q_bias.view(hq, d)
            k = k + kv_gather(self.k_bias.view(1, -1)).view(hk, d)
            v = v + kv_gather(self.v_bias.view(1, -1)).view(hk, d)
        q, k = self.slots.qk_rope(q, k, self.q_norm, self.k_norm, self.eps, seq)
        o = self.slots.core(q, k, v, seq.cu_seqlens, seq.max_q, self.scale)
        if gate is not None:
            o = self.slots.gate(o, gate)
        return self.slots.row_parallel(o.reshape(T, -1), self.o)

    # -- the packed-projection hook (duck-typed; see ops/mm/packed_proj.py) ------------------------

    def packed_proj_members(self) -> tuple[torch.Tensor, ...]:
        """The projection parameters the fused GEMM concatenates, in column order."""
        return (self.q, self.k, self.v) if self.gate is None else (self.q, self.k, self.v, self.gate)

    def packed_proj_roles(self) -> tuple[str, ...]:
        """Return projection roles eligible for packing; exclude projections requiring KV gathering."""
        if not self.placed or self.slots.resolved()["kv_gather"].impl != _seams.NO_MOVEMENT:
            return ()
        return ("q", "k", "v") if self.gate is None else ("q", "k", "v", "gate")

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden}, heads={self.heads}, kv_heads={self.kv_heads}, head_dim={self.head_dim}, "
            f"qk_norm={self.qk_norm!r}, out_gate={self.out_gate!r}, qkv_bias={self.qkv_bias}"
        )


__all__ = ["HELD_DTYPE", "OUT_GATES", "QK_NORMS", "ROPE_STYLES", "Attention"]
