"""Engine state for the SM90 token-recurrence GDN core (selected by ``ops/_dispatch`` on arch sm90).

This is the engine half of ``ops/gdn_sm90``. It is a state-OWNERSHIP change, not a kernel swap: the
family's ``prefill``/``decode`` already take vLLM's own pool layout (fp32 ``[P, hv, 128, 128]``, int32
slot rows, negative = NULL), and because every site evaluates the same per-token recurrence there is
nothing left for the engine to reconstruct at a chunk boundary. So this class is
:class:`~isoexec.ops.gdn_sm90.gdn_recurrent_state.RecurrentGDN` -- the slot->row map, the conv window and
the fp32 running state -- and NOTHING ELSE. Compared with :class:`CprGDN` it drops:

* the **fp32 entry state** and the **boundary resync** (``_resync`` / ``host_resync`` /
  ``layer_batched_resync``): the running state IS the exact state after the last token consumed, so a
  continuation resumes from it bitwise and no boundary has to be recomputed. Nothing here is
  host-driven, which is also why decode captures into a CUDA graph with no lazy-resync driver behind it.
* the four **open-chunk buffers** (``k_buf``/``v_buf``/``g_buf``/``b_buf``, ~200 KiB per slot per layer
  at engine TP8): the boundary pass that re-read them does not exist.
* the **absolute position counter** and its host mirrors: chunk phase is not a thing this family has.
* the **chunk-boundary checkpoint store** (CPR-APC): a checkpoint is legal at every token here, but a
  prefix-cache hit still needs state this private pool never scanned, so prefix caching stays refused
  (:func:`refuse_incompatible_flags`) rather than silently served.

What it keeps, and must keep: vLLM's mamba pages as the slot-id source behind the device slot map
(row 0 is the null row), the conv (``gdn.core`` SUBSUMES ``conv.short``, so the state machine owns it)
as the same native ``causal_conv1d_fn`` / ``causal_conv1d_update`` pair the cpr path runs today, the
``-1`` padding contract for CUDA-graph replay lanes, and the discard-at-sleep arena
(``ISOEXEC_GDN_CPR_SLEEP``) -- now holding only the running state and the conv window.

**What the SELECTION does not move, and why.** The op table still declares
``gdn.core:native_fused_sigmoid`` with ``pins.kernel="cpr"`` on both hosts, so the execution digest
(check 2) cannot tell an sm90 run from a cpr run. That is a limit of the registry's twin-class model,
not an oversight. ``execution_view`` gives every SUBSUMED op the owner's twin class, and the engine's
``gdn.core`` must keep subsuming ``conv.short`` -- the state machine owns the conv and its per-slot
window, and ``common/gdn.py`` runs the conv itself the moment ``conv.short`` appears in the table, so
binding it standalone on the engine would convolve twice. The trainer binds ``conv.short`` standalone
with twin class ``gdn.cpr``, so the engine's ``gdn.core`` impl has to carry ``gdn.cpr`` for the two
views to hash equal -- and ``cuda_recurrence_v1`` is a class of ONE (the package claims no bit
equality with the CPR chain). An ``ImplSpec`` holds a single ``twin_class``, so there is no way to say
"owns the conv stage, twin of nothing" today. Until that model grows the distinction, the guard is
``ops/_dispatch.resolved()``: check 3 REPORTS the resolved family -> package map from both processes
and COMPARES it, so a pair that resolved ``gdn`` differently refuses there.

Rounding schedules recorded on this module's ops:

``gdn.core:cuda_recurrence_v1``
    ``ops/gdn_sm90`` arithmetic version 1, the strict per-token recurrence of ``csrc/recipe.cuh``
    (fp32 state, RN single operations, explicit FMA, 32-chunk balanced folds, in-kernel l2norm and
    gating, one ``bf16_rn`` narrowing on the output). One identity for decode, prefill, chunked
    prefill and trainer forward: a token's bits depend only on its inputs and the prior state, never
    on batch composition, packing, chunk split point or execution plan. Nothing to autotune and no
    boundary to resynchronise. It is NOT bitwise ``native_fused_sigmoid``; the arch seam selects it
    on both hosts at once.

``gdn.state:sm90_pool``
    The running ssm state (fp32 ``[rows, HV, V, K]``, the layout the kernels index directly) plus the
    conv window (bf16), both in the current CUDA memory-pool context so the footprint releases at
    engine sleep. Sized ONCE and never reallocated -- a captured CUDA graph holds the addresses. No
    entry state, no chunk buffers, no position counter.
"""

from __future__ import annotations

import os

import torch

from .gdn_cpr_state import CPR_LAYERS, _dev_idx
from .gdn_recurrent_state import RecurrentGDN, chunked_prefill_enabled

_NOTED = False


def _say(msg: str) -> None:
    """fd 1, not ``logger.info``: vLLM filters INFO out of engine subprocesses."""
    try:
        os.write(1, f"[ISOEXEC-GDN-SM90] pid={os.getpid()} {msg}\n".encode())
    except Exception:  # pragma: no cover - fd 1 closed
        pass


def refuse_incompatible_flags() -> None:
    """Refuse a flag combination this state machine cannot honour.

    Loud on purpose, and in ONE message: each refusal below names a switch whose whole subject
    (a chunk boundary, an entry state, vLLM-owned state pages, an eager prep) this family removed, so
    honouring it is not a matter of degree -- the code it configured is not there. Silently accepting
    it would leave a launch believing it ran a composition nobody wrote.
    """
    global _NOTED
    from .gdn_ops import gdn_kernel_mode, gdn_native_kernels_enabled
    from .gdn_recurrent_state import native_state_enabled

    bad: list[str] = []
    mode = gdn_kernel_mode()
    if mode != "cpr":
        bad.append(
            f"ISOEXEC_GDN_KERNEL={mode!r}: the engine binding rides the cpr branch (private pool, "
            "min-pages, the metadata group alias and the pre-forward lifecycle driver are all scoped "
            "to cpr_mode()); set ISOEXEC_GDN_KERNEL=cpr"
        )
    if not gdn_native_kernels_enabled():
        bad.append(
            "ISOEXEC_GDN_NATIVE_KERNELS=0: this family's core takes the RAW post-conv q/k (l2norm and "
            "gating are in-kernel) and the state machine runs the native causal_conv1d pair. There is "
            "no eager-prep variant of either, so the OFF composition does not exist here"
        )
    if native_state_enabled():
        bad.append(
            "ISOEXEC_GDN_NATIVE_STATE=1: the pool is private (vLLM's mamba pages are a slot-id source "
            "only, which is what ISOEXEC_GDN_CPR_MIN_PAGES then shrinks); binding vLLM's kv_cache "
            "blocks as the state is a different ownership and is not wired"
        )
    from .gdn_cpr_state import cpr_apc_enabled

    if cpr_apc_enabled():
        bad.append(
            "ISOEXEC_GDN_CPR_APC: the boundary-state store keys CHUNK-boundary checkpoints, and this "
            "family has no chunk boundary. A checkpoint would be legal at every token, but nothing "
            "here publishes or adopts one, so a prefix-cache hit would resume state this pool never "
            "scanned -- which is why prefix caching itself is still refused"
        )
    if bad:
        raise RuntimeError(
            "[isoexec-gdn] this arch selects the SM90 token-recurrence GDN core (ops/gdn_sm90), and:\n  - "
            + "\n  - ".join(bad)
        )
    if not _NOTED:
        _NOTED = True
        _say(
            "engine core = gdn.core:cuda_recurrence_v1 (ops/gdn_sm90), no boundary resync, "
            f"no open-chunk buffers; chunked-prefill resume "
            f"{'ON' if chunked_prefill_enabled() else 'OFF (ISOEXEC_GDN_CHUNKED_PREFILL=0)'}"
        )


def build_sm90_gdn(*, max_num_seqs: int, chunk_size: int, **kw) -> "Sm90GDN":
    """Build a :class:`Sm90GDN` sized by the scheduler's concurrency cap.

    ``chunk_size`` is the model's ``GDN.chunk_size``. This family's arithmetic does not read it -- it
    is carried so the engine's pre-forward lifecycle driver, which is shared with cpr, can still ask
    every GDN layer the same question.
    """
    return Sm90GDN(capacity=max_num_seqs, chunk_size=chunk_size, **kw)


class Sm90GDN(RecurrentGDN):
    """RecurrentGDN whose core is ``ops/gdn_sm90``: one identity for decode and (chunked) prefill."""

    #: Read by ``gdn_cpr_state.layer_batched_resync``. There is no boundary to resynchronise here.
    needs_boundary_resync = False

    def __init__(self, *, capacity: int, chunk_size: int, ssm_state=None, conv_state=None, **kw):
        if ssm_state is not None or conv_state is not None:
            raise ValueError(
                "[isoexec-gdn] the SM90 GDN state machine owns its state pool; native vLLM state is "
                "not supported. Unset ISOEXEC_GDN_NATIVE_STATE."
            )
        refuse_incompatible_flags()
        super().__init__(capacity=capacity, **kw)
        # The model fact, carried for the shared driver; never read by the arithmetic (see build_sm90_gdn).
        self.chunk_size = int(chunk_size)
        rows = capacity + 1  # row 0 = null, as in the parent pool
        dev = self.ssm_state.device
        HV, K, V = self.num_v_heads, self.head_k_dim, self.head_v_dim
        if (K, V) != (128, 128):
            raise ValueError(f"[isoexec-gdn] gdn_sm90 is a head_k_dim = head_v_dim = 128 family, got ({K}, {V})")
        # fp32/bf16 are read natively by the kernels; anything else would make ops._params allocate a
        # cast on every call, including inside a captured decode graph.
        for name, t in (("A_log", self.A_log), ("dt_bias", self.dt_bias)):
            if t.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"[isoexec-gdn] gdn_sm90 reads {name} natively in fp32 or bf16, got {t.dtype}; a "
                    "per-call cast would allocate inside the captured decode graph"
                )

        # Discard-at-sleep arena, now just the running state and the conv window (ISOEXEC_GDN_CPR_SLEEP).
        # Both were already published by the base constructor; re-publishing replaces them and re-fires
        # the owner's on_alloc hook, so the module registers the arena views, not the discarded ones.
        from .gdn_cpr_sleep import alloc_cpr_arena, register_layer

        specs = [
            ("ssm_state", (rows, HV, V, K), torch.float32),
            ("conv_state", tuple(self.conv_state.shape), self.conv_state.dtype),
        ]
        arena = alloc_cpr_arena(specs, dev)
        if arena is None:
            self._flat_arena = None
        else:
            self._publish("_flat_arena", arena.pop("_flat"))
            for name, t in arena.items():
                self._publish(name, t)
            register_layer(self, self._flat_arena, capacity)

        # The NULL slot the kernels take (negative = reads nothing, writes nothing). A device
        # constant, because folding a padded replay lane onto it must stay inside the captured graph.
        self._publish("_null32", torch.full((), -1, dtype=torch.int32, device=dev))

        # Kept only so the shared cpr driver can call these without knowing which class it holds; see
        # note_slot_positions. `lazy_resync` is what the driver reads to decide the pools exist.
        self.lazy_resync = True
        self._driver_managed = False
        self._row_pos: dict[int, int] = {}
        # Build the extension HERE: it compiles on first use, and first use must not be a CUDA-graph
        # capture. Pool construction runs at bind, long before capture.
        from ..gdn_sm90._extension import extension

        extension()
        CPR_LAYERS.append(self)

    # -- shared-driver surface -------------------------------------------------------------------
    def note_slot_positions(self, slot_pos) -> None:
        """Latch scheduler lifecycle ownership; the positions themselves have no reader here.

        Under cpr this mirrors each prefill row's absolute position, because the boundary pass needs
        to know how much of the open chunk is already full. This family has no open chunk: a
        continuation resumes from the running state whatever the position is. What the call still
        carries is the latch -- after it, ``_assign_many`` may not LRU-evict a mapped row, because a
        mapped row can belong to a live but temporarily unscheduled request.
        """
        self._driver_managed = True
        if slot_pos is None:
            self._row_pos.clear()
            return
        for slot, pos in slot_pos:
            row = self._slot2row.get(int(slot))
            if row is not None:
                self._row_pos[row] = int(pos)

    def host_resync(self, slot_pos) -> int:
        """No boundary state exists to resynchronise. Returns 0 so a cpr-shaped caller reads "nothing
        pending" rather than being told a resync it asked for succeeded."""
        del slot_pos
        return 0

    def _on_row_released(self, row: int) -> None:
        self._row_pos.pop(int(row), None)

    # -- public API ------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(
        self,
        slots,
        slots_cpu,
        x,
        a,
        b,
        qsl,
        has_initial_state=None,
        conv_metadata=None,
        prefill_query_start_loc=None,
    ):
        """Packed varlen prefill for N prompts; returns ``o [T, HV, DV]``.

        One conv launch and one recurrence launch for the whole batch. A fresh prompt is given the
        NULL input slot rather than a zeroed row: a negative input slot reads nothing, which IS the
        zero initial state, so no row has to be cleared first. A continuation (chunked prefill) takes
        its own row as the input slot and resumes from the running state -- exact, because that state
        is the state after the last token of the previous chunk and this family's arithmetic has no
        chunk phase for it to be out of step with.
        """
        from ..conv_sm90.vendored.causal_conv1d import causal_conv1d_fn
        from ..gdn_sm90.ops import prefill as sm90_prefill

        N = len(slots_cpu)
        dev = x.device
        is_cont = self._continuation_mask(slots_cpu, has_initial_state)
        # Prefill is the only way a request enters a row and is never captured, so all host-side
        # bookkeeping happens here, once for the whole batch, before any device map read.
        rows = self._assign_many(slots_cpu)
        rows_t = _dev_idx(rows, torch.long, dev)
        rows32 = rows_t.to(torch.int32)

        cu = prefill_query_start_loc
        if cu is None:
            cu = _dev_idx(qsl, torch.int32, dev)
        has = _dev_idx(is_cont, torch.bool, dev)
        y = causal_conv1d_fn(
            x.transpose(0, 1),
            self.conv_weight,
            self.conv_bias,
            activation=self.activation,
            conv_states=self.conv_state,
            has_initial_state=has,
            cache_indices=rows32,
            query_start_loc=cu,
            metadata=conv_metadata,
        ).transpose(0, 1)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)

        lens = [qsl[i + 1] - qsl[i] for i in range(N)]
        # A zero-length prefill writes no state (the kernel's per-sequence worker returns before it
        # touches the pool), so a recycled row would keep the previous request's state. vLLM does not
        # schedule one -- the metadata split refuses a row with no tokens -- and this is what makes
        # that a checked fact rather than an assumption.
        empty_fresh = [r for r, c, n in zip(rows, is_cont, lens) if not c and n == 0]
        if empty_fresh:
            self.ssm_state[_dev_idx(empty_fresh, torch.long, dev)] = 0.0

        # The pool slice the kernel reads: [N+1] offsets into THIS call's packed prefill region.
        # A prefix view of a contiguous 1-D tensor, so no copy and no host read.
        o = sm90_prefill(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            cu[: N + 1],
            state=self.ssm_state,
            slot_in=torch.where(has, rows32, self._null32),
            slot_out=rows32,
            max_seqlen=max(lens) if lens else 0,
        )
        return o

    @torch.no_grad()
    def decode(self, slots, x, a, b):
        """One decode step for N requests; returns ``o [N, HV, DV]``.

        Host-free, allocation-shaped by N alone and with no data-dependent control flow, so it
        captures into a CUDA graph as-is -- and, unlike the cpr decode, with nothing left outside the
        graph: there is no boundary to service between replays. ``causal_conv1d_update`` writes its
        output into ``x``, so callers must not reuse ``x`` after this returns.
        """
        from ..conv_sm90.vendored.causal_conv1d import causal_conv1d_update
        from ..gdn_sm90.ops import decode as sm90_decode

        rows, rows32 = self._rows_pair(slots)
        y = causal_conv1d_update(
            x,
            self.conv_state,
            self.conv_weight,
            self.conv_bias,
            self.activation,
            conv_state_indices=rows32,
        )
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        # Unknown slots and padded replay lanes resolve to row 0 (the slot map's null row). This
        # family's null lane is a NEGATIVE slot -- it reads nothing and writes nothing -- so fold row
        # 0 onto it instead of letting padding lanes read and write a real pool row.
        o = sm90_decode(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            self.ssm_state,
            torch.where(rows32 > 0, rows32, self._null32),
        )
        # LRU bookkeeping for the private pool, as in the base class: GPU->GPU, keeps _assign's LRU
        # true, and duplicate padded row-0 indices all write the same value.
        self._clock += 1
        self.last_used[rows] = self._clock
        return o
