"""SM90 Gated DeltaNet core, chunk-parallel with recurrent decode: one arithmetic identity for decode,
(chunked) prefill and trainer forward.

Arithmetic version 1 is the chunk form of ``csrc/recipe.cuh``: chunks of 64 tokens aligned to absolute
sequence position, tensor-core contractions with a declared chain structure, an fp32 boundary state.
Prefill evaluates all rows of all chunks in parallel (with one sequential pass over chunks for the
boundary states); decode evaluates the one row a new token adds and, when that row completes a chunk,
replaces the boundary state in the same launch. Every per-token quantity is row-separable, so a token's
output and the state it leaves depend only on the sequence's tokens -- never on batch composition,
packing, split points, execution plan, or whether the tokens arrived by prefill or by decode.

Tensors (engine and trainer use the same kernels):
  q, k  [T, hk, 128] bf16, raw (l2 normalization is in-kernel)
  v     [T, hv, 128] bf16
  a, b  [T, hv]      bf16 (gate and beta logits; gating is in-kernel)
  A_log, dt_bias [hv] fp32 or bf16 (read natively), anything else is widened once
  state :class:`CprState` pool; slots are int32 rows, negative = NULL (reads nothing / writes nothing)
  out   [T, hv, 128] bf16
hv must be a multiple of hk; head counts need not be powers of two.
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from isoexec.ops.gdn.gdn_cpr_sm90._extension import extension

D = 128
C = 64
NPOS = 8   # position copies per record (csrc/state.cuh)
SCALE = 1.0 / math.sqrt(D)

# Count launch submissions (including graph capture), not device-side graph replays.
# These are this core's witnesses; the shared engine bookkeeping counters cannot prove its use.
_CALLS = {"prefill": 0, "trainer_forward": 0, "decode": 0}


def census():
    return {"served": sum(_CALLS.values()), **_CALLS}


@lru_cache(None)
def record_layout() -> dict:
    """Byte offsets of the sections of one (slot, head) state record (``csrc/state.cuh``)."""
    return dict(extension().record_layout())


@lru_cache(None)
def _kb_index() -> torch.Tensor:
    """Storage offset of k^ element (i, d) in a Wide<64> image (csrc/tile.cuh): two 64-column halves of
    64 rows, chunk c of row i at chunk position c ^ (i & 7)."""
    i = torch.arange(C).view(C, 1)
    d = torch.arange(D).view(1, D)
    return ((d >> 6) * C * 64 + i * 64 + (((d & 63) >> 3) ^ (i & 7)) * 8 + (d & 7)).reshape(-1)


@lru_cache(None)
def _sh_index() -> torch.Tensor:
    """Storage offset of S^ element (v, d) in the mma A-fragment image (csrc/state.cuh)."""
    v = torch.arange(D).view(D, 1)
    d = torch.arange(D).view(1, D)
    lane = 4 * (v % 8) + (d // 2) % 4
    reg = (v // 8) % 2 + 2 * ((d // 8) % 2)
    return ((((v // 16) * 8 + d // 16) * 32 + lane) * 8 + reg * 2 + d % 2).reshape(-1)


@lru_cache(None)
def _cols_index() -> torch.Tensor:
    """Storage offset of element (v, i) in a Cols<128> image (csrc/tile.cuh): 16-row slabs, each chunk-major."""
    v = torch.arange(D).view(D, 1)
    i = torch.arange(C).view(1, C)
    return (((((v >> 4) << 3) + (i >> 3)) * 16 + (v & 15)) * 8 + (i & 7)).reshape(-1)


@dataclass(frozen=True)
class CprState:
    """The recurrent state pool: one record per (slot, value head).

    A record is the fp32 boundary state ``S`` [128 v, 128 d] of the open chunk with its bf16 image
    ``sh`` = rn(S), the open chunk's rows (``kb`` k^ -- bf16 [64 i, 128 d]; ``vb`` v and ``db`` delta
    -- bf16 value-major [128 v, 64 i]; these three are stored as the shared-memory tile images decode
    reads, and their properties return logical copies; ``xb`` rows of (I+L)^-1 -- fp32 [64, 64]; ``pb`` the open 16-row
    block's rows of P -- fp32 [16, 64];
    ``gb``/``bb`` the cumulative log decay and beta -- fp32 [64]) and ``pos``, the number of tokens the
    slot has consumed. Only rows ``[0, pos % 64)`` of the buffers are meaningful. A slot is fresh when
    ``pos == 0`` and ``S == 0``; a NULL input slot stands for exactly that.

    With ``work`` supplied, ``data`` holds only S/position, ``sh`` is derived,
    and ``work_indices`` maps each active slot to its request-owned open rows.
    Cached boundary slots require no open rows. The arithmetic is identical.
    """

    data: torch.Tensor   # uint8 [P, hv, record bytes]
    work: torch.Tensor | None = None
    work_indices: torch.Tensor | None = None

    @classmethod
    def allocate_by_request(cls, rows: int, hv: int, request_rows: int, work_indices: torch.Tensor, device):
        """Keep fp32 S/position per slot, and open-chunk buffers per active request.

        Only boundary slots may be copied without their request's work. The caller maps
        each active mamba slot to a distinct positive request row before invoking the core.
        """
        if request_rows < 1:
            raise ValueError("request state needs its padding row")
        layout = record_layout()
        return cls(torch.zeros(rows, hv, layout["slot_bytes"], device=device, dtype=torch.uint8),
                   torch.empty(request_rows, hv, layout["work_bytes"], device=device, dtype=torch.uint8),
                   work_indices)

    @classmethod
    def allocate(cls, rows: int, hv: int, device, *, zero: bool = True) -> CprState:
        nbytes = record_layout()["bytes"]
        make = torch.zeros if zero else torch.empty
        return cls(make(rows, hv, nbytes, device=device, dtype=torch.uint8))

    @property
    def rows(self) -> int:
        return self.data.size(0)

    @property
    def hv(self) -> int:
        return self.data.size(1)

    def _section(self, name: str, nbytes: int, dtype, shape):
        off = record_layout()[name]
        data = self.data
        if self.work is not None:
            if name == "pos":
                off = record_layout()["slot_pos"]
            elif name != "S":
                # Inspection only: request work is not physically laid out by mamba slot.
                data = self.work[self.work_indices.long()]
                off -= record_layout()["kb"]
        return data[:, :, off:off + nbytes].view(dtype).view(self.rows, self.hv, *shape)

    @property
    def S(self) -> torch.Tensor:
        """fp32 [P, hv, 128, 128] boundary state (value-major).

        With request work this is a logical copy; ``load_initial`` writes the state.
        """
        if self.work is not None:
            layout = record_layout()
            upper = self.data[:, :, :layout["slot_lo"]].view(torch.int16)
            shifts = torch.arange(8, device=self.data.device, dtype=torch.int32)
            flags = self.data[:, :, layout["slot_round"]:layout["slot_pos"]].int()
            flags = ((flags.unsqueeze(-1) >> shifts) & 1).reshape(self.rows, self.hv, D * D)
            upper = ((upper.int() - flags) & 0xffff)[:, :, _sh_index().to(self.data.device)]
            upper = upper.view(self.rows, self.hv, D, D)
            lower = self._slot_low().view(self.rows, self.hv, D, D).int() & 0xffff
            return ((upper << 16) | lower).view(torch.float32)
        return self._section("S", D * D * 4, torch.float32, (D, D))

    def _slot_low(self):
        layout = record_layout()
        return self.data[:, :, layout["slot_lo"]:layout["slot_round"]].view(torch.int16)

    def _sh_raw(self) -> torch.Tensor:
        return self._section("sh", D * D * 2, torch.bfloat16, (D * D,))

    @property
    def sh(self) -> torch.Tensor:
        """bf16 [P, hv, 128, 128]: rn(S), the operand every decode step reads (a copy; stored as the mma
        A-fragment image, csrc/state.cuh)."""
        if self.work is not None:
            return extension().state_sh(self.data)[0]
        return self._sh_raw()[:, :, _sh_index().to(self.data.device)].view(self.rows, self.hv, D, D)

    def set_sh(self, idx: torch.Tensor, value: torch.Tensor) -> None:
        """Store bf16 [n, hv, 128, 128] ``value`` as the S^ image of rows ``idx``."""
        if self.work is not None:
            raise ValueError("request state derives sh from its fp32 S")
        inv = torch.argsort(_sh_index()).to(self.data.device)
        self._sh_raw()[idx] = value.reshape(*value.shape[:-2], D * D)[..., inv]

    def _image(self, name: str, index: torch.Tensor, shape) -> torch.Tensor:
        """A bf16 buffer stored as a shared-memory tile image, gathered into its logical layout (a copy)."""
        raw = self._section(name, C * D * 2, torch.bfloat16, (C * D,))
        return raw[:, :, index.to(raw.device)].view(self.rows, self.hv, *shape)

    @property
    def kb(self) -> torch.Tensor:
        """bf16 [P, hv, 64 i, 128 d] (a copy; stored as a Wide<64> tile image)."""
        return self._image("kb", _kb_index(), (C, D))

    @property
    def vb(self) -> torch.Tensor:
        """bf16 [P, hv, 128 v, 64 i] (a copy; stored as a Cols<128> image: 16-row slabs, chunk-major)."""
        return self._image("vb", _cols_index(), (D, C))

    @property
    def db(self) -> torch.Tensor:
        """bf16 [P, hv, 128 v, 64 i] (a copy; stored as a Cols<128> image: 16-row slabs, chunk-major)."""
        return self._image("db", _cols_index(), (D, C))

    @property
    def xb(self) -> torch.Tensor:
        return self._section("xb", C * C * 4, torch.float32, (C, C))

    @property
    def pb(self) -> torch.Tensor:
        """fp32 [P, hv, 16, 64]: rows of P for the open 16-row block (row 16B + r at r)."""
        return self._section("pb", 16 * C * 4, torch.float32, (16, C))

    @property
    def gb(self) -> torch.Tensor:
        return self._section("gb", C * 4, torch.float32, (C,))

    @property
    def bb(self) -> torch.Tensor:
        return self._section("bb", C * 4, torch.float32, (C,))

    @property
    def pos(self) -> torch.Tensor:
        """int32 [P, hv, NPOS] tokens consumed: NPOS equal copies (one per decode CTA of a head, so the
        CTAs never order against each other). Assigning through this view sets every copy."""
        return self._section("pos", 4 * NPOS, torch.int32, (NPOS,))

    def reset(self, slots: torch.Tensor) -> None:
        """Make ``slots`` fresh (zero boundary state, position 0). Stale buffer rows need no clearing."""
        idx = slots.long()
        if self.work is not None:
            self.data.index_fill_(0, idx, 0)
            return
        self.S[idx] = 0.0
        if self.work is None:
            self._sh_raw()[idx] = 0
        self.pos[idx] = 0

    def load_initial(self, slots: torch.Tensor, S0: torch.Tensor) -> None:
        """Start ``slots`` at position 0 from the fp32 [n, hv, 128, 128] initial states ``S0``."""
        idx = slots.long()
        S0 = S0.to(torch.float32)
        if self.work is not None:
            layout = record_layout()
            bits = S0.view(torch.int32).reshape(len(idx), self.hv, D * D)
            raw_upper, lower = ((bits >> 16) & 0xffff), bits.to(torch.int16)
            rounded = S0.bfloat16().view(torch.int16).reshape_as(raw_upper).int() & 0xffff
            nan = (bits & 0x7fffffff) > 0x7f800000
            upper = torch.where(nan, raw_upper + ((raw_upper & 0x7f) == 0).int(), rounded)
            inverse = torch.argsort(_sh_index()).to(self.data.device)
            self.data[:, :, :layout["slot_lo"]].view(torch.int16)[idx] = upper[:, :, inverse].to(torch.int16)
            self._slot_low()[idx] = lower
            changed = (upper != raw_upper)[:, :, inverse].to(torch.int64)
            powers = 1 << torch.arange(8, device=self.data.device, dtype=torch.int64)
            packed = (changed.view(len(idx), self.hv, -1, 8) * powers).sum(-1).to(torch.uint8)
            self.data[:, :, layout["slot_round"]:layout["slot_pos"]][idx] = packed
            self.pos[idx] = 0
            return
        self.S[idx] = S0
        if self.work is None:
            self.set_sh(idx, S0.to(torch.bfloat16))   # round-to-nearest-even, the recipe's rn()
        self.pos[idx] = 0


def adjacent_qkv_view(q, k, v):
    """Read adjacent packed q/k/v columns without copying; decline other storage layouts."""
    tensors = (q, k, v)
    if any(type(t) is not torch.Tensor or t.layout != torch.strided or t.ndim != 3
           or t.is_meta or t.is_neg() or t.is_conj() or t.stride(2) != 1
           or t.stride(1) != t.shape[2] for t in tensors):
        return None
    if any(t.device != q.device or t.dtype != q.dtype or t.shape[0] != q.shape[0]
           or (q.shape[0] > 1 and t.stride(0) != q.stride(0)) for t in (k, v)):
        return None
    widths = [t.shape[1] * t.shape[2] for t in tensors]
    # unflatten may compact a singleton row's otherwise unobservable stride.
    row_stride = q.stride(0) if q.shape[0] > 1 else sum(widths)
    if (q.shape[0] == 0 or row_stride < sum(widths) or q.data_ptr() % 16
            or row_stride * q.element_size() % 16):
        return None
    storage = q.untyped_storage().data_ptr()
    if (any(t.untyped_storage().data_ptr() != storage for t in (k, v))
            or k.storage_offset() != q.storage_offset() + widths[0]
            or v.storage_offset() != k.storage_offset() + widths[1]):
        return None
    return q.as_strided((q.shape[0], sum(widths)), (row_stride, 1))


def split_qkv_views(y, hk: int, hv: int, a=None, b=None):
    """Aligned q/k/v column views of a packed convolution output, or ``None``.

    This family's kernels read row/head strides directly, including strided a/b.
    No values are copied or transformed. Unexpected layouts keep the engine's
    existing materialization path; all predicates use host tensor metadata.
    """
    if hk <= 0 or hv <= 0 or hv % hk:
        return None
    kd, vd = hk * D, hv * D
    if (y.dtype != torch.bfloat16 or y.ndim != 2 or y.shape[1] != 2 * kd + vd
            or y.stride(1) != 1 or y.stride(0) % 8 or y.data_ptr() % 16):
        return None
    want_ab = a is not None or b is not None
    if want_ab and (a is None or b is None or a.shape != (y.shape[0], hv) or b.shape != a.shape
                    or a.dtype != y.dtype or b.dtype != y.dtype or a.device != y.device or b.device != y.device):
        return None
    q = y[:, :kd].view(y.shape[0], hk, D)
    k = y[:, kd:2 * kd].view(y.shape[0], hk, D)
    v = y[:, 2 * kd:].view(y.shape[0], hv, D)
    return (q, k, v, a, b) if want_ab else (q, k, v)


def _check_inputs(q, k, v, a, b):
    for name, t in (("q", q), ("k", k), ("v", v), ("a", a), ("b", b)):
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise ValueError(f"gdn_cpr_sm90: {name} must be a CUDA tensor")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"gdn_cpr_sm90: {name} must be bfloat16, got {t.dtype}")
    if q.dim() != 3 or k.shape != q.shape or q.size(2) != D:
        raise ValueError(f"gdn_cpr_sm90: q/k must be [T, hk, {D}], got {tuple(q.shape)} / {tuple(k.shape)}")
    if v.dim() != 3 or v.size(0) != q.size(0) or v.size(2) != D:
        raise ValueError(f"gdn_cpr_sm90: v must be [T, hv, {D}], got {tuple(v.shape)}")
    hk, hv = q.size(1), v.size(1)
    if hk <= 0 or hv % hk:
        raise ValueError(f"gdn_cpr_sm90: value heads ({hv}) must be a multiple of key heads ({hk})")
    if a.shape != (q.size(0), hv) or b.shape != a.shape:
        raise ValueError(f"gdn_cpr_sm90: a/b must be [T, hv], got {tuple(a.shape)} / {tuple(b.shape)}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        # rows are streamed with 16-byte asynchronous copies
        if t.stride(2) != 1 or t.data_ptr() % 16 or t.stride(0) % 8 or t.stride(1) % 8:
            raise ValueError(f"gdn_cpr_sm90: {name} rows must be contiguous and 16-byte aligned")


def _params(A_log, dt_bias, hv, device):
    """fp32 and bf16 parameters are both read natively; anything else is widened once, here."""
    keep = (torch.float32, torch.bfloat16)
    A, dt = A_log.detach(), dt_bias.detach()
    A = A.contiguous() if (A.dtype in keep and A.device == device) else A.to(device=device, dtype=torch.float32).contiguous()
    dt = dt.contiguous() if (dt.dtype in keep and dt.device == device) else dt.to(device=device, dtype=torch.float32).contiguous()
    if A.dtype != dt.dtype:
        A, dt = A.float().contiguous(), dt.float().contiguous()
    if A.shape != (hv,) or dt.shape != (hv,):
        raise ValueError(f"gdn_cpr_sm90: A_log/dt_bias must be [{hv}]")
    return A, dt


def _check_out(out, n, hv, dev):
    if out is None:
        return torch.empty(n, hv, D, device=dev, dtype=torch.bfloat16)
    if (out.shape != (n, hv, D) or out.dtype != torch.bfloat16 or out.stride(2) != 1 or out.data_ptr() % 16
            or out.stride(0) % 8 or out.stride(1) % 8):
        raise ValueError("gdn_cpr_sm90: out must be bf16 [n, hv, 128] with contiguous, 16-byte aligned rows")
    return out


def _check_state(state, hv, dev):
    if not isinstance(state, CprState):
        raise ValueError("gdn_cpr_sm90: state must be a CprState pool")
    t = state.data
    nbytes = record_layout()["slot_bytes" if state.work is not None else "bytes"]
    if (t.dtype != torch.uint8 or t.dim() != 3 or t.size(1) != hv or t.size(2) != nbytes
            or t.device != dev or not t.is_contiguous()):
        raise ValueError(f"gdn_cpr_sm90: state must be a contiguous uint8 [P, {hv}, {nbytes}] "
                         f"CprState pool on {dev}")
    if state.work is not None:
        w, ix = state.work, state.work_indices
        if (w.dtype != torch.uint8 or w.ndim != 3 or w.shape[0] < 1
                or w.shape[1:] != (hv, record_layout()["work_bytes"])
                or w.device != dev or not w.is_contiguous() or ix is None or ix.dtype != torch.int32
                or ix.shape != (state.rows,) or ix.device != dev or not ix.is_contiguous()):
            raise ValueError("gdn_cpr_sm90: invalid request work or mamba-slot mapping")


def _check_slots(name, slots, n, dev):
    if not (isinstance(slots, torch.Tensor) and slots.dtype == torch.int32 and slots.numel() == n
            and slots.device == dev):
        raise ValueError(f"gdn_cpr_sm90: {name} must be int32 [{n}] on {dev}")
    return slots.contiguous()


def _check_cu(cu_seqlens, T):
    if not (isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.is_cuda and cu_seqlens.dtype == torch.int32
            and cu_seqlens.dim() == 1 and cu_seqlens.numel() >= 1):
        raise ValueError("gdn_cpr_sm90: cu_seqlens must be an int32 CUDA tensor [N + 1]")
    n = cu_seqlens.numel() - 1
    if n == 0 and T > 0:
        raise ValueError(f"gdn_cpr_sm90: {T} tokens but no sequences (cu_seqlens has one entry)")
    return n


def _max_chunks(cu_seqlens_cpu, n, T, stateful):
    """The workspace bound (chunks). From the host copy of cu_seqlens, if given, the pack's own count
    (stateful: each sequence may start anywhere in its open chunk); else -1, the bound for any lengths
    (T / 64 + 2N, prefill.cu). A host copy is validated: it must describe the same pack."""
    if cu_seqlens_cpu is None:
        return -1
    if not (isinstance(cu_seqlens_cpu, torch.Tensor) and cu_seqlens_cpu.device.type == "cpu"
            and cu_seqlens_cpu.numel() == n + 1):
        raise ValueError(f"gdn_cpr_sm90: cu_seqlens_cpu must be a CPU tensor [{n + 1}]")
    cu = cu_seqlens_cpu.numpy().astype(np.int64)   # host arithmetic: a few numpy ops, not torch dispatches
    lens = cu[1:] - cu[:-1]
    if cu[0] != 0 or cu[-1] != T or (lens < 0).any():
        raise ValueError(f"gdn_cpr_sm90: cu_seqlens_cpu must rise from 0 to T = {T}")
    reach = lens + (C - 1 if stateful else 0)   # the open chunk's rows before the call, at most C - 1
    return int(np.where(lens > 0, (reach + C - 1) // C, 0).sum())


def _sweep_rows(sweep_rows):
    if sweep_rows is None:
        return 0   # the kernel chooses (csrc/sweep.cu)
    if sweep_rows not in (16, 32):
        raise ValueError(f"gdn_cpr_sm90: sweep_rows must be 16, 32 or None, got {sweep_rows!r}")
    return int(sweep_rows)


# Test hook: bit 0 is a compatibility no-op after separating the sweep/output launches;
# bit 1 oversubscribes the output grid, and bit 2 chains all sequences in one sweep group.
# Results are bitwise identical under every schedule.
_SCHEDULE = 0


@contextlib.contextmanager
def _sweep_schedule(*, on_demand=False, oversubscribe=False, one_group=False):
    global _SCHEDULE
    before, _SCHEDULE = _SCHEDULE, int(on_demand) | 2 * int(oversubscribe) | 4 * int(one_group)
    try:
        yield
    finally:
        _SCHEDULE = before


# Test hook: force "two_pass", "fused", or "prepared"; None uses choose_prefill_mode.
_MODE = None


@contextlib.contextmanager
def _prefill_mode(mode):
    global _MODE
    if mode not in (None, "two_pass", "fused", "prepared"):
        raise ValueError(f"gdn_cpr_sm90: prefill mode {mode!r}")
    before, _MODE = _MODE, mode
    try:
        yield
    finally:
        _MODE = before


def choose_prefill_mode(n, T, hv, cu_seqlens_cpu=None):
    """Choose an execution plan without inspecting device data: 0 two-pass, 1 fully fused, 2 prepared.

    On the measured H100 grid, parallel WY followed by the prepared state/output walk wins for
    balanced, multi-chunk packs with at least 64 sequence-head items. Single-chunk packs and few long
    sequences keep the two-pass path. Without host lengths, or outside the measured length range,
    keep that general path as well. Fully fused remains available to the private test/tuning hook;
    it has no broad crossover advantage over prepared on the measured grid.
    """
    if _MODE is not None:
        return {"two_pass": 0, "fused": 1, "prepared": 2}[_MODE]
    if n < 16 or n * hv < 64 or T <= n * C or T > n * 1280:
        return 0
    if not (isinstance(cu_seqlens_cpu, torch.Tensor) and cu_seqlens_cpu.device.type == "cpu"
            and cu_seqlens_cpu.ndim == 1 and cu_seqlens_cpu.numel() == n + 1):
        return 0
    lengths = np.diff(cu_seqlens_cpu.numpy().astype(np.int64))
    # A long outlier leaves a sequence-owned CTA running after its peers finish. Do not infer a
    # balanced pack from its average, and avoid charging two launches to mostly single-chunk items.
    if lengths.min() <= C or lengths.max() * n > 2 * T:
        return 0
    return 2


def prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, state=None, slot_in=None, slot_out=None, out=None,
            max_seqlen=None, sweep_rows=None, cu_seqlens_cpu=None):
    """Packed varlen prefill. Returns ``out`` [T, hv, 128] bf16 and updates ``state[slot_out]``.

    Sequence ``n`` (tokens ``cu_seqlens[n] .. cu_seqlens[n+1]``) continues from ``state[slot_in[n]]``
    (NULL = fresh) and leaves its state in ``state[slot_out[n]]`` (defaults to ``slot_in``; NULL =
    discard). Without ``state`` every sequence starts fresh and nothing is written back (trainer). A pack
    with no tokens still moves its sequences' slots (``slot_out`` holds the state afterwards, as for any
    other pack). A slot written by one sequence must
    not be read by another sequence of the same call.

    ``cu_seqlens_cpu`` (optional, the host copy of ``cu_seqlens``) sizes the workspace to the pack's
    chunks; without it the workspace is sized for any lengths. ``max_seqlen`` is accepted for API parity
    with existing callers and is not needed. ``sweep_rows`` (16 or 32 value rows per sequential CTA; None chooses)
    is an execution choice; results are bitwise identical.
    """
    del max_seqlen
    rows = _sweep_rows(sweep_rows)
    _check_inputs(q, k, v, a, b)
    T, hv = q.size(0), v.size(1)
    dev = q.device
    n = _check_cu(cu_seqlens, T)
    A, dt = _params(A_log, dt_bias, hv, dev)
    out = _check_out(out, T, hv, dev)
    if n <= 0 or (T == 0 and state is None):
        return out
    if state is None:
        if slot_in is not None or slot_out is not None:
            raise ValueError("gdn_cpr_sm90: slots given without a state pool")
        extension().prefill(q, k, v, a, b, A, dt, cu_seqlens.contiguous(), None, None, None, out, SCALE, rows,
                            _max_chunks(cu_seqlens_cpu, n, T, False), [], _SCHEDULE,
                            choose_prefill_mode(n, T, hv, cu_seqlens_cpu), None, None)
        _CALLS["prefill"] += 1
        return out
    _check_state(state, hv, dev)
    slot_in = _check_slots("slot_in", slot_in, n, dev)
    slot_out = slot_in if slot_out is None else _check_slots("slot_out", slot_out, n, dev)
    extension().prefill(q, k, v, a, b, A, dt, cu_seqlens.contiguous(), state.data, slot_in, slot_out, out, SCALE,
                        rows, _max_chunks(cu_seqlens_cpu, n, T, True), [], _SCHEDULE,
                        choose_prefill_mode(n, T, hv, cu_seqlens_cpu), state.work, state.work_indices)
    _CALLS["prefill"] += 1
    return out


def trainer_forward(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, save_states=False, cu_seqlens_cpu=None):
    """Stateless prefill with backward intermediates in FLA's layouts; output bits match ``prefill``.

    Returns ``(out, saved)``; ``saved`` holds ``qn``, ``kn`` [T, hk, 128] bf16 (l2-normalized, ``qn``
    without the attention scale), ``q_rstd``, ``k_rstd`` [T, hk] fp32 (inverse norms), ``v`` [T, hv, 128]
    (the values, contiguous), ``A`` [T, hv, 64] bf16 ((I + L)^-1 row of each token in its chunk), ``w``
    [T, hv, 128] bf16, ``h`` [NT, hv, 128, 128] bf16 (``S^`` at each chunk start, value-major = FLA's
    ``state_v_first``; the sequences' chunks back to back, NT allocated as ``T // 64 + N``) and ``v_new``
    [T, hv, 128] bf16 (the deltas). ``u`` is not saved: the backward does not read it.
    The default ``save_states=False`` leaves out ``w``, ``h`` and ``v_new`` (empty tensors); backward recomputes
    them from what is kept; that keeps about 40% of the full saves' memory at hk = 4, hv = 8.
    """
    _check_inputs(q, k, v, a, b)
    T, hk, hv = q.size(0), q.size(1), v.size(1)
    dev = q.device
    n = _check_cu(cu_seqlens, T)
    A, dt = _params(A_log, dt_bias, hv, dev)
    out = _check_out(None, T, hv, dev)
    saved = dict(qn=torch.empty(T, hk, 128, device=dev, dtype=torch.bfloat16), kn=torch.empty(T, hk, 128, device=dev, dtype=torch.bfloat16),
                 q_rstd=torch.empty(T, hk, device=dev, dtype=torch.float32),
                 k_rstd=torch.empty(T, hk, device=dev, dtype=torch.float32),
                 v=torch.empty(T, hv, 128, device=dev, dtype=torch.bfloat16), A=torch.empty(T, hv, 64, device=dev, dtype=torch.bfloat16),
                 **{name: torch.empty(*(shape if save_states else (0,)), device=dev, dtype=torch.bfloat16) for name, shape in (
                     ("w", (T, hv, 128)), ("h", (T // 64 + max(n, 0), hv, 128, 128)),
                     ("v_new", (T, hv, 128)))})
    if n > 0 and T > 0:
        extension().prefill(q, k, v, a, b, A, dt, cu_seqlens.contiguous(), None, None, None, out, SCALE, 0,
                            _max_chunks(cu_seqlens_cpu, n, T, False), list(saved.values()), _SCHEDULE,
                            choose_prefill_mode(n, T, hv, cu_seqlens_cpu), None, None)
        _CALLS["trainer_forward"] += 1
    return out, saved


_DECODE_SPLITS = (1, 2, 4, 8)


def _tensor_byte_span(tensor):
    """Conservative address interval for strided rows; inspect metadata without a device read."""
    if (type(tensor) is not torch.Tensor or tensor.layout != torch.strided or tensor.is_meta
            or tensor.numel() == 0 or any(stride < 0 for stride in tensor.stride())):
        return None
    begin = tensor.data_ptr()
    if not begin:
        return None
    last = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return begin, begin + (last + 1) * tensor.element_size()


def _late_state_load_eligible(state, slot_in, slot_out, inputs, out, *, fresh_output):
    """Prove early work/output stores cannot overwrite a delayed state fragment load.

    Byte intervals permit disjoint views of a shared arena. Read-only buffers may
    alias each other, as packed projection views and equal input/output slot arrays do.
    The existing per-lane slot/request-work ownership preconditions still apply.
    """
    if not fresh_output or state.work is None or state.work_indices is None:
        return False
    buffers = (state.data, state.work, out, *inputs, slot_in, slot_out, state.work_indices)
    if any(type(tensor) is not torch.Tensor or tensor.device != state.data.device for tensor in buffers):
        return False
    writable = [_tensor_byte_span(t) for t in (state.data, state.work, out)]
    readonly = [_tensor_byte_span(t) for t in (*inputs, slot_in, slot_out, state.work_indices)]
    if any(span is None for span in writable + readonly):
        return False

    def overlaps(a, b):
        return a[0] < b[1] and b[0] < a[1]

    return (not any(overlaps(a, b) for index, a in enumerate(writable) for b in writable[index + 1:])
            and not any(overlaps(read, write) for read in readonly for write in writable))


def choose_decode_split(num_seqs: int, hv: int) -> int:
    """CTAs per head for a decode step (execution only; every split is bitwise identical). Few heads in
    flight want a head's rows read and processed by several SMs at once; from ~128 heads the grid fills
    the machine and repeating the key-side work per CTA adds overhead."""
    heads = num_seqs * hv
    if heads <= 64:
        return 4
    if heads <= 128:
        return 2
    return 1


def decode_order(state, slot_in):
    """int32 [N], a permutation of the lanes for ``decode(order=...)``: the sequences whose token completes
    its chunk (row 63) first, both groups in lane order.

    A CTA at row 63 also replaces the boundary state and runs about four times as long as the others; a
    launch ends with its last CTA, so with those sequences spread over the grid every step waits for one of
    them. Device ops only (capturable). Every head of a slot holds the same position: head 0 is read.
    """
    slot_in = _check_slots("slot_in", slot_in, slot_in.size(0), state.data.device)
    live = slot_in >= 0
    pos = state.pos[:, 0, 0].index_select(0, slot_in.clamp_min(0).long())
    first = ((pos & (C - 1)) == C - 1) & live
    ahead, behind = first.cumsum(0), (~first).cumsum(0)
    rank = torch.where(first, ahead - 1, ahead[-1] + behind - 1)
    lanes = torch.arange(slot_in.size(0), device=slot_in.device, dtype=torch.int32)
    return torch.empty_like(lanes).scatter_(0, rank, lanes)


def decode(q, k, v, a, b, A_log, dt_bias, state, slot_in, *, slot_out=None, out=None, split=None, order=None):
    """One token per sequence: q/k [N, hk, 128], v [N, hv, 128], a/b [N, hv]. Returns out [N, hv, 128] bf16.

    A single launch with no workspace and no host interaction (capturable in a CUDA graph, NULL lanes
    included). When a sequence's token completes its chunk, the same launch replaces its boundary state.
    ``split`` (CTAs per head: 1, 2, 4 or 8) is an execution choice; results are bitwise identical.
    ``order`` (:func:`decode_order`; split 1 on request-owned state) is an execution choice as well: CTA
    block ``lane`` evaluates sequence ``order[lane]``.
    """
    _check_inputs(q, k, v, a, b)
    N, hv = q.size(0), v.size(1)
    dev = q.device
    A, dt = _params(A_log, dt_bias, hv, dev)
    _check_state(state, hv, dev)
    slot_in = _check_slots("slot_in", slot_in, N, dev)
    slot_out = slot_in if slot_out is None else _check_slots("slot_out", slot_out, N, dev)
    fresh_output = out is None
    out = _check_out(out, N, hv, dev)
    if N == 0:
        return out
    split = choose_decode_split(N, hv) if split is None else split
    if split not in _DECODE_SPLITS:
        raise ValueError(f"gdn_cpr_sm90: unsupported decode split {split}")
    # CPU compilation kept REG=168 for every request-owned variant. R1's
    # stack fell 72 -> 64 bytes, while R2/R4/R8 rose 32 -> 56. Keep those
    # small-batch splits on the original schedule until measured evidence
    # supports extending this candidate.
    use_late = (split == 1 and os.environ.get("ISOEXEC_GDN_CPR_LATE_STATE_LOAD", "0") == "1"
                and _late_state_load_eligible(state, slot_in, slot_out, (q, k, v, a, b, A, dt), out,
                                              fresh_output=fresh_output))
    impl = extension()
    if order is not None and N:
        if split != 1 or state.work is None:
            raise ValueError("gdn_cpr_sm90: decode order needs split 1 and request-owned state")
        impl.decode_ordered(q, k, v, a, b, A, dt, state.data, slot_in, slot_out, out, SCALE,
                            state.work, state.work_indices, order)
        _CALLS["decode"] += 1
        return out
    run = impl.decode_late if use_late else impl.decode
    run(q, k, v, a, b, A, dt, state.data, slot_in, slot_out, out, SCALE, split,
        state.work, state.work_indices)
    _CALLS["decode"] += 1
    return out
