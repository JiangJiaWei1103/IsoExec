"""SM90 Gated DeltaNet core: one arithmetic identity for decode, (chunked) prefill and trainer forward.

Arithmetic version 1 is the strict per-token recurrence of ``csrc/recipe.cuh`` (fp32 state, RN single
operations, explicit FMA, 32-chunk balanced folds). A token's output and state bits depend only on its
inputs and the prior state, so decode == prefill == trainer replay by construction, for any batch, packing,
chunk split or execution plan.

Tensors (engine and trainer use the same kernels):
  q, k  [T, hk, 128] bf16, raw (not normalized; l2 normalization is in-kernel)
  v     [T, hv, 128] bf16
  a, b  [T, hv]      bf16 (gate and beta logits; gating is in-kernel)
  A_log, dt_bias [hv] any float dtype (widened to fp32 by an exact/RN cast here)
  state [P, hv, 128, 128] fp32 pool, layout (V, K); slots are int32 rows, negative = none
  out   [T, hv, 128] bf16
hv must be a multiple of hk; head counts need not be powers of two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from ._extension import extension

D = 128
NW = 4


def _check_inputs(q, k, v, a, b):
    for name, t in (("q", q), ("k", k), ("v", v), ("a", a), ("b", b)):
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise ValueError(f"gdn_sm90: {name} must be a CUDA tensor")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"gdn_sm90: {name} must be bfloat16, got {t.dtype}")
    if q.dim() != 3 or k.shape != q.shape or q.size(2) != D:
        raise ValueError(f"gdn_sm90: q/k must be [T, hk, {D}], got {tuple(q.shape)} / {tuple(k.shape)}")
    if v.dim() != 3 or v.size(0) != q.size(0) or v.size(2) != D:
        raise ValueError(f"gdn_sm90: v must be [T, hv, {D}], got {tuple(v.shape)}")
    hk, hv = q.size(1), v.size(1)
    if hk <= 0 or hv % hk:
        raise ValueError(f"gdn_sm90: value heads ({hv}) must be a multiple of key heads ({hk})")
    if a.shape != (q.size(0), hv) or b.shape != a.shape:
        raise ValueError(f"gdn_sm90: a/b must be [T, hv], got {tuple(a.shape)} / {tuple(b.shape)}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.stride(2) != 1:
            raise ValueError(f"gdn_sm90: {name} needs a contiguous last dimension")


def _params(A_log, dt_bias, hv, device):
    """fp32 and bf16 parameters are both read natively; anything else is widened once, here."""
    keep = (torch.float32, torch.bfloat16)
    A = A_log.detach()
    dt = dt_bias.detach()
    A = A.contiguous() if (A.dtype in keep and A.device == device) else A.to(device=device, dtype=torch.float32).contiguous()
    dt = dt.contiguous() if (dt.dtype in keep and dt.device == device) else dt.to(device=device, dtype=torch.float32).contiguous()
    if A.dtype != dt.dtype:
        A, dt = A.float().contiguous(), dt.float().contiguous()
    if A.shape != (hv,) or dt.shape != (hv,):
        raise ValueError(f"gdn_sm90: A_log/dt_bias must be [{hv}]")
    return A, dt


@dataclass(frozen=True)
class Plan:
    """Execution plan of the windowed recurrence (never part of the arithmetic).

    ``lanes_per_row`` cuts the 32-chunk fold tree at a different level: each lane folds its own chunks
    in-thread (the same adjacent-pairs subtree) and the lanes merge the rest by butterfly. Fewer lanes
    per row means less cross-lane work per row (throughput) and a longer per-token dependency chain
    (latency).
    """

    rows_per_lane: int = 1
    window: int = 16
    lanes_per_row: int = 32

    @property
    def rows_per_worker(self) -> int:
        return NW * (32 // self.lanes_per_row) * self.rows_per_lane

    @property
    def groups(self) -> int:
        return D // self.rows_per_worker


_PLANS = {
    (1, 8, 32), (1, 16, 32), (1, 32, 32), (2, 16, 32), (2, 32, 32), (4, 16, 32), (4, 32, 32), (8, 16, 32),
    (1, 16, 16), (1, 32, 16), (2, 16, 16), (2, 32, 16), (4, 16, 16),
    (1, 16, 8), (1, 32, 8), (2, 16, 8), (2, 32, 8),
    (1, 16, 4), (1, 32, 4),
}


def choose_plan(num_seqs: int, max_seqlen: int, hv: int) -> Plan:
    """Execution heuristic measured on H100 (never changes bits).

    Few workers (a single long prompt) are latency-bound, so one row per lane and a wide window; more
    workers than the machine has CTA slots are throughput-bound, so rows pack into lanes. The
    thresholds come from the plan sweep over the production shapes (hv 4/6/8/12, 1-5 sequences,
    T 2048-10240): /mnt/local_storage/logs/gdn-sm90-bench-20260917/plan_sweep.txt.
    """
    workers = num_seqs * hv
    if workers <= 4:
        return Plan(1, 32, 32)          # one long prompt: pure latency
    if workers <= 8:
        return Plan(2, 32, 32)
    if workers <= 12:
        return Plan(2, 32, 16)
    if max_seqlen >= 8192:              # a long lane still sets the latency, but rows must pack
        return Plan(2, 32, 16) if workers <= 40 else Plan(2, 16, 32)
    if workers <= 24:
        return Plan(2, 16, 32)
    if max_seqlen <= 2560:
        return Plan(2, 16, 16)
    return Plan(2, 16, 32) if workers <= 40 else Plan(2, 16, 16)


@lru_cache(maxsize=32)
def _stateless(n: int, hv: int, dev: torch.device):
    """The zero-initial-state, no-write-back case (trainer, fresh prompts): one dead pool row and N NULL
    slots, cached so a forward call allocates nothing for them."""
    return (torch.empty(1, hv, D, D, device=dev, dtype=torch.float32),
            torch.full((n,), -1, device=dev, dtype=torch.int32))


def prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, state=None, slot_in=None, slot_out=None, plan=None,
            out=None, max_seqlen=None):
    """Packed varlen recurrence. Returns ``out`` [T, hv, 128] bf16; updates ``state[slot_out]`` in place.

    ``cu_seqlens`` is int32 CUDA [N+1]. Without ``state`` every sequence starts from zero and no state is
    written. ``plan`` is an execution choice; results are bitwise identical for every plan. ``max_seqlen``
    only steers that choice (the longest lane sets the latency); pass it when the host already knows it,
    otherwise the mean lane length is used -- never read from ``cu_seqlens``, which would be a host sync.
    """
    _check_inputs(q, k, v, a, b)
    T, hk, hv = q.size(0), q.size(1), v.size(1)
    dev = q.device
    if not (isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.is_cuda and cu_seqlens.dtype == torch.int32):
        raise ValueError("gdn_sm90: cu_seqlens must be an int32 CUDA tensor")
    n = cu_seqlens.numel() - 1
    A, dt = _params(A_log, dt_bias, hv, dev)
    if out is None:
        out = torch.empty(T, hv, D, device=dev, dtype=torch.bfloat16)
    if T == 0 or n <= 0:
        return out
    if state is None:
        state, slot_in = _stateless(n, hv, dev)   # cached: a dead row and N NULL slots
        slot_out = slot_in
    else:
        if state.dtype != torch.float32 or state.shape[1:] != (hv, D, D) or not state.is_contiguous():
            raise ValueError("gdn_sm90: state must be a contiguous fp32 [P, hv, 128, 128] pool")
        if slot_in is None or slot_in.dtype != torch.int32 or slot_in.numel() != n:
            raise ValueError("gdn_sm90: slot_in must be int32 [N]")
        slot_out = slot_in if slot_out is None else slot_out
    plan = plan or choose_plan(n, int(max_seqlen) if max_seqlen else -(-T // n), hv)
    if (plan.rows_per_lane, plan.window, plan.lanes_per_row) not in _PLANS:
        raise ValueError(f"gdn_sm90: unsupported plan {plan}")
    G, RPB = plan.groups, plan.rows_per_worker
    VP = max(8, RPB)
    kq = torch.empty(hk, T, 256, device=dev, dtype=torch.float32)
    gb = torch.empty(hv, T, 4, device=dev, dtype=torch.float32)
    ext = extension()
    ext.prep(q, k, a, b, A, dt, kq, gb, 1.0 / math.sqrt(D))
    vr = torch.empty(hv, G, T, VP, device=dev, dtype=torch.bfloat16)
    ext.regroup_v(v, vr, RPB)
    orb = torch.empty(hv, G, T, VP, device=dev, dtype=torch.bfloat16)
    ext.recur(kq, gb, vr, orb, state, cu_seqlens.contiguous(), slot_in.contiguous(), slot_out.contiguous(),
              plan.rows_per_lane, plan.window, plan.lanes_per_row)
    ext.scatter_out(orb, out, RPB)
    return out


_DECODE_ROWS = (4, 8, 16, 32, 2, 1)  # 2 and 1 split a head's 128 rows over 2 / 4 workers


def choose_decode_rows(num_seqs: int) -> int:
    """Rows per lane for a decode step (execution only). Tiny batches want more workers per head; large
    batches want fewer, bigger workers. Measured on H100 (see PERFORMANCE.md)."""
    if num_seqs <= 8:
        return 1
    if num_seqs <= 16:
        return 2
    return 4


def decode(q, k, v, a, b, A_log, dt_bias, state, slot_in, *, slot_out=None, out=None, rows_per_lane=None):
    """One token per sequence: q/k [N, hk, 128], v [N, hv, 128], a/b [N, hv]. Returns out [N, hv, 128] bf16."""
    _check_inputs(q, k, v, a, b)
    N, hv = q.size(0), v.size(1)
    dev = q.device
    A, dt = _params(A_log, dt_bias, hv, dev)
    if state.dtype != torch.float32 or state.shape[1:] != (hv, D, D) or not state.is_contiguous():
        raise ValueError("gdn_sm90: state must be a contiguous fp32 [P, hv, 128, 128] pool")
    if slot_in.dtype != torch.int32 or slot_in.numel() != N or not slot_in.is_cuda:
        raise ValueError("gdn_sm90: slot_in must be int32 CUDA [N]")
    slot_out = slot_in if slot_out is None else slot_out
    if out is None:
        out = torch.empty(N, hv, D, device=dev, dtype=torch.bfloat16)
    if out.stride(2) != 1:
        raise ValueError("gdn_sm90: out needs a contiguous last dimension")
    if N == 0:
        return out
    rows_per_lane = choose_decode_rows(N) if rows_per_lane is None else rows_per_lane
    if rows_per_lane not in _DECODE_ROWS:
        raise ValueError(f"gdn_sm90: unsupported decode plan rows_per_lane={rows_per_lane}")
    extension().decode(q, k, v, a, b, A, dt, state, slot_in.contiguous(), slot_out.contiguous(), out,
                       1.0 / math.sqrt(D), rows_per_lane)
    return out
