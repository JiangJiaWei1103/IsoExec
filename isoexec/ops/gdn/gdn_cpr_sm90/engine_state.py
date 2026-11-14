"""Engine state for this family: the vLLM-facing state machine over a :class:`~.ops.CprState` pool.

Shared state ownership supplies the slot map, convolution window and installed
``causal_conv1d_fn`` / ``causal_conv1d_update`` adapters, padding contract, and
discard-at-sleep arena. The full pool owns a 168,704-byte CPR record per
(row, value head). SGLang can instead keep fp32 upper/lower bits, cached rounding
bits and position per mamba slot, and keep open-chunk rows per request.
Chunk-boundary resync happens inside the decode launch for CUDA graph capture.

This module connects the provider to ``gdn.shared`` and the convolution package;
the arithmetic kernels do not import the shared engine layer.
"""

from __future__ import annotations

import os

import torch

from isoexec.ops.gdn.conv_sm90.vendored import causal_conv1d as conv
from isoexec.ops.gdn.gdn_cpr_sm90 import ops
from isoexec.ops.gdn.gdn_cpr_sm90._extension import extension
from isoexec.ops.gdn.shared.gdn_cpr_sleep import alloc_cpr_arena, register_layer
from isoexec.ops.gdn.shared.gdn_cpr_state import CPR_LAYERS, _dev_idx, cpr_apc_enabled
from isoexec.ops.gdn.shared.gdn_ops import gdn_kernel_mode, gdn_native_kernels_enabled
from isoexec.ops.gdn.shared.gdn_recurrent_state import RecurrentGDN, chunked_prefill_enabled, native_state_enabled

_NOTED = False


def _say(msg: str) -> None:
    """fd 1, not ``logger.info``: vLLM filters INFO out of engine subprocesses."""
    try:
        os.write(1, f"[ISOEXEC-GDN-CPR-SM90] pid={os.getpid()} {msg}\n".encode())
    except Exception:  # pragma: no cover - fd 1 closed
        pass


def refuse_incompatible_flags() -> None:
    """Require the CPR branch, in-kernel preparation, a private pool, and no APC store."""
    global _NOTED
    bad: list[str] = []
    mode = gdn_kernel_mode()
    if mode != "cpr":
        bad.append(f"ISOEXEC_GDN_KERNEL={mode!r}: the engine binding rides the cpr branch; set ISOEXEC_GDN_KERNEL=cpr")
    if not gdn_native_kernels_enabled():
        bad.append("ISOEXEC_GDN_NATIVE_KERNELS=0: this family's core takes the RAW post-conv q/k (l2norm and "
                   "gating are in-kernel); there is no eager-prep variant")
    if native_state_enabled():
        bad.append("ISOEXEC_GDN_NATIVE_STATE=1: the pool is private (vLLM's mamba pages are a slot-id source only)")
    if cpr_apc_enabled():
        bad.append("ISOEXEC_GDN_CPR_APC: no boundary-state store is published or adopted by this family, so a "
                   "prefix-cache hit would resume state this pool never scanned")
    if bad:
        raise RuntimeError("[isoexec-gdn] the selected GDN core is ops/gdn/gdn_cpr_sm90, and:\n  - " + "\n  - ".join(bad))
    if not _NOTED:
        _NOTED = True
        _say("engine core = gdn.core:cuda_cpr_v1 (ops/gdn/gdn_cpr_sm90), in-kernel boundary resync; chunked-prefill "
             f"resume {'ON' if chunked_prefill_enabled() else 'OFF (ISOEXEC_GDN_CHUNKED_PREFILL=0)'}")


def build_cpr_sm90_gdn(*, max_num_seqs: int, chunk_size: int, **kw) -> CprSm90GDN:
    """Build a :class:`CprSm90GDN` sized by the scheduler's concurrency cap (``chunk_size`` is carried for the
    shared lifecycle driver; this family's chunk is fixed at 64 by its recipe)."""
    return CprSm90GDN(capacity=max_num_seqs, chunk_size=chunk_size, **kw)


class CprSm90GDN(RecurrentGDN):
    """RecurrentGDN whose core is ``ops/gdn/gdn_cpr_sm90`` and whose ``ssm_state`` is a record pool."""

    #: Read by ``gdn_cpr_state.layer_batched_resync``: the resync is inside the decode launch.
    needs_boundary_resync = False
    #: The selected core reads alpha/beta strides, so callers need not compact them.
    accepts_strided_ab = True
    #: Row-addressed callers may share one normalized recurrence slot tensor across layers.
    accepts_decode_slot_in = True

    def __init__(self, *, capacity: int, chunk_size: int, ssm_state=None, conv_state=None,
                 request_rows: int | None = None, work_indices: torch.Tensor | None = None, **kw):
        if chunk_size != ops.C:
            raise ValueError(f"[isoexec-gdn] gdn_cpr_sm90 requires chunk_size={ops.C}, got {chunk_size}")
        if ssm_state is not None or conv_state is not None:
            raise ValueError("[isoexec-gdn] the gdn_cpr_sm90 state machine owns its state pool; native vLLM state "
                             "is not supported. Unset ISOEXEC_GDN_NATIVE_STATE.")
        refuse_incompatible_flags()
        super().__init__(capacity=capacity, _allocate_ssm=request_rows is None, **kw)
        self.chunk_size = int(chunk_size)
        rows = capacity + 1   # row 0 = null, as in the parent pool
        dev = self.ssm_state.device
        HV, K, V = self.num_v_heads, self.head_k_dim, self.head_v_dim
        if (K, V) != (128, 128):
            raise ValueError(f"[isoexec-gdn] gdn_cpr_sm90 is a head_k_dim = head_v_dim = 128 family, got ({K}, {V})")
        for name, t in (("A_log", self.A_log), ("dt_bias", self.dt_bias)):
            if t.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"[isoexec-gdn] gdn_cpr_sm90 reads {name} natively in fp32 or bf16, got {t.dtype}; "
                                 "a per-call cast would allocate inside the captured decode graph")
        nbytes = ops.record_layout()["bytes"]
        if request_rows is not None:
            # SGLang addresses slots directly. Its request rows own the open-chunk
            # buffers; radix snapshots contain only S/position and convolution.
            self.records = ops.CprState.allocate_by_request(rows, HV, request_rows, work_indices, dev)
            self._publish("ssm_state", self.records.data)
            self._publish("request_work", self.records.work)
            self._flat_arena = None
        else:
            self._allocate_records(rows, HV, nbytes, dev, capacity)
        self._publish("_null32", torch.full((), -1, dtype=torch.int32, device=dev))
        self.lazy_resync = True
        self._driver_managed = False
        self._row_pos: dict[int, int] = {}
        extension()   # compile at bind, never under CUDA-graph capture
        CPR_LAYERS.append(self)

    def _allocate_records(self, rows, HV, nbytes, dev, capacity):
        specs = [("ssm_state", (rows, HV, nbytes), torch.uint8),
                 ("conv_state", tuple(self.conv_state.shape), self.conv_state.dtype)]
        arena = alloc_cpr_arena(specs, dev)
        if arena is None:
            self._flat_arena = None
            self._publish("ssm_state", torch.zeros(rows, HV, nbytes, dtype=torch.uint8, device=dev))
        else:
            self._publish("_flat_arena", arena.pop("_flat"))
            for name, t in arena.items():
                self._publish(name, t)
            register_layer(self, self._flat_arena, capacity)
        self.records = ops.CprState(self.ssm_state)

    def _split_qkv_raw(self, y: torch.Tensor, a=None, b=None):
        """Keep the aligned convolution output's column views for this stride-aware core."""
        views = ops.split_qkv_views(y, self.num_k_heads, self.num_v_heads, a, b)
        return super()._split_qkv_raw(y, a, b) if views is None else views

    # -- shared-driver surface ------------------------------------------
    def note_slot_positions(self, slot_pos) -> None:
        """Latch scheduler lifecycle ownership; positions live in the records, so none are mirrored."""
        self._driver_managed = True
        if slot_pos is None:
            self._row_pos.clear()
            return
        for slot, pos in slot_pos:
            row = self._slot2row.get(int(slot))
            if row is not None:
                self._row_pos[row] = int(pos)

    def host_resync(self, slot_pos) -> int:
        """Nothing to resynchronise on the host (the decode launch replaces boundary states itself)."""
        del slot_pos
        return 0

    def _on_row_released(self, row: int) -> None:
        self._row_pos.pop(int(row), None)

    # -- public API ------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, slots, slots_cpu, x, a, b, qsl, has_initial_state=None, conv_metadata=None,
                prefill_query_start_loc=None):
        """Packed varlen prefill for N prompts; returns ``o [T, HV, DV]``. A fresh prompt takes the NULL
        input slot (a negative slot reads nothing, which is the fresh record, empty prompts included); a
        continuation takes its own row and resumes from its record."""
        N = len(slots_cpu)
        dev = x.device
        is_cont = self._continuation_mask(slots_cpu, has_initial_state)
        rows = self._assign_many(slots_cpu)
        rows32 = _dev_idx(rows, torch.long, dev).to(torch.int32)
        cu = prefill_query_start_loc
        if cu is None:
            cu = _dev_idx(qsl, torch.int32, dev)
        has = _dev_idx(is_cont, torch.bool, dev)
        # Installation may happen after this state module is imported. Resolve the
        # live adapter so trainer and engine always execute the installed recipe.
        y = conv.causal_conv1d_fn(x.transpose(0, 1), self.conv_weight, self.conv_bias, activation=self.activation,
                             conv_states=self.conv_state, has_initial_state=has, cache_indices=rows32,
                             query_start_loc=cu, metadata=conv_metadata).transpose(0, 1)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        return ops.prefill(q, k, v, a, b, self.A_log, self.dt_bias, cu[: N + 1], state=self.records,
                           slot_in=torch.where(has, rows32, self._null32), slot_out=rows32,
                           cu_seqlens_cpu=torch.as_tensor(list(qsl[: N + 1]), dtype=torch.int64))

    @torch.no_grad()
    def decode(self, slots, x, a, b):
        """One decode step for N requests; returns ``o [N, HV, DV]``. Host-free and shaped by N alone, so
        it captures into a CUDA graph as-is; ``causal_conv1d_update`` writes its output into ``x``."""
        rows, rows32 = self._rows_pair(slots)
        y = conv.causal_conv1d_update(x, self.conv_state, self.conv_weight, self.conv_bias, self.activation,
                                 conv_state_indices=rows32)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        # the slot map's null row 0 (unknown slots, padded replay lanes) is this family's NULL lane
        o = ops.decode(q, k, v, a, b, self.A_log, self.dt_bias, self.records,
                       torch.where(rows32 > 0, rows32, self._null32))
        self._clock += 1
        self.last_used[rows] = self._clock
        return o

    # -- row-addressed API: the host names pool rows itself, with no slot map and no host row ids -----
    def row_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(conv_state, ssm_state)``, each ``[rows, ...]``: everything one pool row holds. A record
        carries its own position. With request-owned open rows these tensors are sufficient at a
        chunk boundary; otherwise a move must also preserve the request's work. An all-zero row is fresh."""
        return self.conv_state, self.ssm_state

    @torch.no_grad()
    def prefill_rows(self, x, a, b, cu, cu_host, *, conv_rows, has, slot_in, slot_out):
        """Packed varlen prefill addressed by pool rows; returns ``o [T, HV, DV]``.

        Sequence ``s`` convolves from row ``conv_rows[s]`` when ``has[s]`` and leaves its window there
        (a negative row is neither read nor written). Its recurrence continues from row ``slot_in[s]``
        and leaves its state in row ``slot_out[s]`` (negative: fresh / discard); a row one sequence
        writes must not be read by another sequence of the same call. ``conv_rows``, ``slot_in`` and
        ``slot_out`` are int32 and ``has`` bool, one entry per sequence, on the device; ``cu_host`` is
        the host copy of ``cu``."""
        y = conv.causal_conv1d_fn(x.transpose(0, 1), self.conv_weight, self.conv_bias, activation=self.activation,
                             conv_states=self.conv_state, has_initial_state=has, cache_indices=conv_rows,
                                 query_start_loc=cu, metadata=None, null_block_id=-1).transpose(0, 1)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        n = len(cu_host) - 1
        return ops.prefill(q, k, v, a, b, self.A_log, self.dt_bias, cu[: n + 1], state=self.records,
                           slot_in=slot_in, slot_out=slot_out,
                           cu_seqlens_cpu=torch.as_tensor(list(cu_host), dtype=torch.int64))

    @torch.no_grad()
    def decode_order(self, slot_in):
        """The grid order of this step's decode launches (``ops.decode_order``), or None when the records
        or the batch do not take one. Every layer's records hold the same positions before a step, so one
        layer's order serves the step."""
        if self.records.work is None or ops.choose_decode_split(slot_in.size(0), self.records.hv) != 1:
            return None
        return ops.decode_order(self.records, slot_in)

    @torch.no_grad()
    def decode_rows(self, rows32, x, a, b, *, slot_in=None, order=None):
        """One decode step for N requests on rows ``rows32`` (int32; a row ``<= 0`` is a padded lane).
        Host-free and shaped by N alone, so it captures into a CUDA graph as-is.
        ``slot_in`` may carry the caller's once-per-step normalization of rows32
        (positive rows retained, padding set to -1); convolution still reads rows32.
        ``order`` is the step's :meth:`decode_order`.
        """
        y = conv.causal_conv1d_update(x, self.conv_state, self.conv_weight, self.conv_bias, self.activation,
                                 conv_state_indices=rows32)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        recurrence_rows = torch.where(rows32 > 0, rows32, self._null32) if slot_in is None else slot_in
        order_kw = {} if order is None else {"order": order}
        return ops.decode(q, k, v, a, b, self.A_log, self.dt_bias, self.records, recurrence_rows, **order_kw)

    @torch.no_grad()
    def decode_qkv_rows(self, rows32, q, k, v, a, b, *, slot_in=None, order=None):
        """Read the packed projection's q/k/v prefix directly, keeping its operands unchanged.

        Only the installed SM90 convolution recipe admits row-strided input.
        Other adapters and independent q/k/v allocations keep the existing cat path.
        """
        from isoexec.ops.gdn.conv_sm90 import integration as conv_integration

        mixed = (ops.adjacent_qkv_view(q, k, v)
                 if conv.causal_conv1d_update is conv_integration.causal_conv1d_update else None)
        if mixed is None:
            return self.decode_rows(rows32, torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=-1),
                                    a, b, slot_in=slot_in, order=order)
        # A fresh destination is required: q/k/v still belong to the in_proj output,
        # alongside z/alpha/beta, and this binding must not mutate its operands.
        y = conv.causal_conv1d_update(mixed, self.conv_state, self.conv_weight, self.conv_bias,
                                     activation=self.activation, conv_state_indices=rows32, inplace=False)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        recurrence_rows = torch.where(rows32 > 0, rows32, self._null32) if slot_in is None else slot_in
        order_kw = {} if order is None else {"order": order}
        return ops.decode(q, k, v, a, b, self.A_log, self.dt_bias, self.records, recurrence_rows, **order_kw)
