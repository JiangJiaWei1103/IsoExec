"""Integer route indices and byte copies for fixed-capacity engine EP dispatch.

No floating-point arithmetic: activations and probabilities travel as int16/int32 words.
Large prefill batches keep the existing dispatcher; these kernels target decode.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _route_slots(IDS, MAP, SLOTS, TOKENS, COUNTS, R: tl.constexpr, K: tl.constexpr,
                 LOCAL: tl.constexpr, CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    peer = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    expert = tl.load(IDS + r, r < R, other=0)
    owned = (r < R) & (expert // LOCAL == peer)
    within = tl.cumsum(owned.to(tl.int32)) - 1
    slot = peer * CAPACITY + within
    tl.store(MAP + slot, r, owned)
    tl.store(SLOTS + r, slot.to(tl.int64), owned)
    tl.store(TOKENS + r, (r // K).to(tl.int64), owned)
    tl.store(COUNTS + peer, tl.sum(owned.to(tl.int32), 0))


@triton.jit
def _pack_routes(X, IDS, PROBS, MAP, ROWS, META, ASC, P: tl.constexpr, H: tl.constexpr,
                 K: tl.constexpr, LOCAL: tl.constexpr, PAD: tl.constexpr,
                 BR: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BH + tl.arange(0, BH)
    route = tl.load(MAP + rows, rows < P, other=-1)
    live = (rows < P) & (route >= 0)
    token = route // K
    words = tl.load(X + token[:, None] * H + cols[None, :], live[:, None] & (cols[None, :] < H), other=0)
    tl.store(ROWS + rows[:, None] * H + cols[None, :], words, (rows[:, None] < P) & (cols[None, :] < H))
    if tl.program_id(1) == 0:
        expert = tl.load(IDS + route, live, other=0)
        probability_bits = tl.load(PROBS + route, live, other=0)
        tl.store(META + rows * 2, tl.where(live, expert % LOCAL, PAD), rows < P)
        tl.store(META + rows * 2 + 1, probability_bits, rows < P)
        # Top-k IDs are distinct. This is their ascending-expert ordinal,
        # equivalent to argsort().argsort(), without touching score values.
        j = tl.arange(0, BK)
        other = tl.load(IDS + token[:, None] * K + j[None, :], live[:, None] & (j[None, :] < K), other=0)
        ordinal = tl.sum(((other < expert[:, None]) & (j[None, :] < K)).to(tl.int32), 1)
        tl.store(ASC + route, ordinal.to(tl.int64), live)


def can_pack(x, indices, probs) -> bool:
    routes = indices.numel()
    return (x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.bfloat16, torch.float16)
            and indices.dtype in (torch.int32, torch.int64) and probs.dtype == torch.float32
            and x.is_contiguous() and indices.is_contiguous() and probs.is_contiguous()
            and 0 < routes <= 8192 and 0 < indices.shape[1] <= 32 and x.numel() < 2**31)


def pack_routes(x, indices, probs, *, ep: int, local_experts: int, capacity: int, padding_expert: int):
    """Return the existing dispatch tensors with identical words and route order."""
    routes, k, hidden = indices.numel(), indices.shape[1], x.shape[1]
    slots = torch.empty(routes, dtype=torch.int64, device=x.device)
    tokens, ascending = torch.empty_like(slots), torch.empty_like(slots)
    inverse = torch.full((ep * capacity,), -1, dtype=torch.int32, device=x.device)
    counts = torch.empty(ep, dtype=torch.int32, device=x.device)
    rows = torch.empty((ep * capacity, hidden), dtype=x.dtype, device=x.device)
    metadata = torch.empty((ep * capacity, 2), dtype=torch.int32, device=x.device)
    _route_slots[(ep,)](indices, inverse, slots, tokens, counts, routes, k, local_experts, capacity,
                         triton.next_power_of_2(routes), num_warps=4)
    _pack_routes[(triton.cdiv(ep * capacity, 32), triton.cdiv(hidden, 128))](
        x.view(torch.int16), indices, probs.view(torch.int32), inverse, rows.view(torch.int16), metadata,
        ascending, ep * capacity, hidden, k, local_experts, padding_expert, 32, 128, triton.next_power_of_2(k),
        num_warps=4)
    return slots, tokens, ascending, rows, metadata, counts


@triton.jit
def _restore_terms(BACK, SLOTS, ASC, OUT, R: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                   BR: tl.constexpr, BH: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    slot = tl.load(SLOTS + r, r < R, other=0)
    ascending = tl.load(ASC + r, r < R, other=0)
    dest = (r // K) * K + ascending
    words = tl.load(BACK + slot[:, None] * H + h[None, :], (r[:, None] < R) & (h[None, :] < H), other=0)
    tl.store(OUT + dest[:, None] * H + h[None, :], words, (r[:, None] < R) & (h[None, :] < H))


def restore_terms(back, slots, ascending, top_k: int):
    """Copy returned FP32 terms directly into their unchanged ascending-expert fold slots."""
    rows, hidden = slots.numel(), back.shape[1]
    out = torch.empty((rows, hidden), dtype=back.dtype, device=back.device)
    _restore_terms[(triton.cdiv(rows, 32), triton.cdiv(hidden, 128))](
        back.view(torch.int32), slots, ascending, out.view(torch.int32), rows, hidden, top_k, 32, 128,
        num_warps=4)
    return out
