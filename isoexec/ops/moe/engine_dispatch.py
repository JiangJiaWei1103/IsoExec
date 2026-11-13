"""Integer route indices and byte copies for fixed-capacity engine EP dispatch.

No floating-point arithmetic: activations and probabilities travel as int16/int32 words.
Token batches through an 8192-token TP4 prefill use the same bounded integer scans.
Batches exceeding the per-shard route bound keep the existing dispatcher.
"""

import torch
import triton
import triton.language as tl

from isoexec.ops.collectives.pik_bootstrap import ensure_pik

ensure_pik()
from pik.fastlaunch import launch_runtime as launch  # noqa: E402


def launch_prefix(kernel, grid, *args, **kwargs):
    """Compile every bounded scan BLOCK at the first eager use of this model geometry."""
    plan = getattr(kernel, "_isoexec_prefix_plan", None)
    if plan is None:
        block_index = next(p.num for p in kernel.params if p.name == "BLOCK")
        constants = tuple(p.num for p in kernel.params if p.is_constexpr and p.name != "BLOCK")
        plan = (block_index, constants, set())
        kernel._isoexec_prefix_plan = plan
    block_index, constants, ready = plan
    key = (args[0].device, args[0].dtype, args[0].data_ptr() & 15, tuple(args[i] for i in constants))
    if key not in ready and not torch.cuda.is_current_stream_capturing():
        warm_args = list(args)
        for power in range(15):
            block = 1 << power
            warm_args[block_index] = block
            options = kwargs | {"num_warps": 16 if block > 8192 else 4}
            # warmup=True compiles and caches; it never executes on these buffers.
            kernel.run(*warm_args, grid=grid, warmup=True, **options)
        ready.add(key)
    return launch(kernel, grid, *args, **kwargs)


@triton.jit(do_not_specialize=['R', 'CAPACITY'])
def _route_slots(IDS, MAP, SLOTS, TOKENS, COUNTS, R: tl.int32, K: tl.constexpr,
                 LOCAL: tl.constexpr, CAPACITY: tl.int32, BLOCK: tl.constexpr):
    peer = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    expert = tl.load(IDS + r, r < R, other=0)
    owned = (r < R) & (expert // LOCAL == peer)
    within = tl.cumsum(owned.to(tl.int32)) - 1
    slot = peer * CAPACITY + within
    tl.store(MAP + slot, r, owned)
    tl.store(SLOTS + r, slot.to(tl.int64), owned)
    tl.store(TOKENS + r, (r // K).to(tl.int64), owned)
    count = tl.sum(owned.to(tl.int32), 0)
    tl.store(COUNTS + peer, count)
    if BLOCK <= 2048:
        # Prefix destinations are [0, count); padding destinations are disjoint.
        tl.store(MAP + peer * CAPACITY + r, -1, (CAPACITY <= BLOCK) & (r >= count) & (r < CAPACITY))


@triton.jit(do_not_specialize=['P'])
def _pack_routes(X, IDS, PROBS, MAP, ROWS, META, ASC, P: tl.int32, H: tl.constexpr,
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
            and 0 < routes <= 16384 and 0 < indices.shape[1] <= 32 and x.numel() < 2**31)


def pack_routes(x, indices, probs, *, ep: int, local_experts: int, capacity: int, padding_expert: int):
    """Return the existing dispatch tensors with identical words and route order."""
    routes, k, hidden = indices.numel(), indices.shape[1], x.shape[1]
    slots = torch.empty(routes, dtype=torch.int64, device=x.device)
    tokens, ascending = torch.empty_like(slots), torch.empty_like(slots)
    block = triton.next_power_of_2(routes)
    inverse = (torch.empty((ep * capacity,), dtype=torch.int32, device=x.device) if capacity <= block <= 2048
               else torch.full((ep * capacity,), -1, dtype=torch.int32, device=x.device))
    counts = torch.empty(ep, dtype=torch.int32, device=x.device)
    rows = torch.empty((ep * capacity, hidden), dtype=x.dtype, device=x.device)
    metadata = torch.empty((ep * capacity, 2), dtype=torch.int32, device=x.device)
    launch_prefix(_route_slots, (ep,), indices, inverse, slots, tokens, counts, routes, k, local_experts, capacity,
                         block, num_warps=16 if routes > 8192 else 4)
    launch(_pack_routes, (triton.cdiv(ep * capacity, 32), triton.cdiv(hidden, 128)),
        x.view(torch.int16), indices, probs.view(torch.int32), inverse, rows.view(torch.int16), metadata,
        ascending, ep * capacity, hidden, k, local_experts, padding_expert, 32, 128, triton.next_power_of_2(k),
        num_warps=4)
    return slots, tokens, ascending, rows, metadata, counts


@triton.jit(do_not_specialize=['R'])
def _restore_terms(BACK, SLOTS, ASC, OUT, R: tl.int32, H: tl.constexpr, K: tl.constexpr,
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
    launch(_restore_terms, (triton.cdiv(rows, 32), triton.cdiv(hidden, 128)),
        back.view(torch.int32), slots, ascending, out.view(torch.int32), rows, hidden, top_k, 32, 128,
        num_warps=4)
    return out


@triton.jit(do_not_specialize=['T', 'RANK', 'CAP'])
def _expert_input_map(IDS, MAP, T: tl.int32, K: tl.constexpr, WORLD: tl.constexpr,
                      RANK: tl.int32, LOCAL: tl.constexpr, CAP: tl.int32,
                      SI0: tl.constexpr, SI1: tl.constexpr, BLOCK: tl.constexpr):
    source = tl.program_id(0)
    start, end = T * source // WORLD, T * (source + 1) // WORLD
    r = tl.arange(0, BLOCK)
    expert = tl.load(IDS + (start + r // K).to(tl.int64) * SI0 + (r % K) * SI1,
                     r < (end - start) * K, other=0)
    owned = (r < (end - start) * K) & (expert // LOCAL == RANK)
    within = tl.cumsum(owned.to(tl.int32)) - 1
    tl.store(MAP + source * CAP + within, start * K + r, owned)
    if BLOCK <= 2048:
        count = tl.sum(owned.to(tl.int32), 0)
        tl.store(MAP + source * CAP + r, -1, (CAP <= BLOCK) & (r >= count) & (r < CAP))


@triton.jit(do_not_specialize=['P'])
def _expert_payload(X, IDS, PROBS, MAP, ROWS, META, P: tl.int32, H: tl.constexpr,
                    K: tl.constexpr, LOCAL: tl.constexpr, PAD: tl.constexpr,
                    SX0: tl.constexpr, SX1: tl.constexpr, SI0: tl.constexpr, SI1: tl.constexpr,
                    SP0: tl.constexpr, SP1: tl.constexpr, BR: tl.constexpr, BH: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    route = tl.load(MAP + row, row < P, other=-1)
    live = (row < P) & (route >= 0)
    token, j = (route // K).to(tl.int64), route % K
    words = tl.load(X + token[:, None] * SX0 + h[None, :] * SX1,
                    live[:, None] & (h[None, :] < H), other=0)
    tl.store(ROWS + row[:, None] * H + h[None, :], words, (row[:, None] < P) & (h[None, :] < H))
    if tl.program_id(1) == 0:
        expert = tl.load(IDS + token * SI0 + j * SI1, live, other=0)
        probability = tl.load(PROBS + token * SP0 + j * SP1, live, other=0)
        tl.store(META + row * 2, tl.where(live, expert % LOCAL, PAD), row < P)
        tl.store(META + row * 2 + 1, probability, row < P)


@triton.jit(do_not_specialize=['START', 'R', 'CAP'])
def _return_slots(IDS, SLOTS, TOKENS, COUNTS, START: tl.int32, R: tl.int32,
                  K: tl.constexpr, LOCAL: tl.constexpr, CAP: tl.int32,
                  SI0: tl.constexpr, SI1: tl.constexpr, BLOCK: tl.constexpr):
    peer = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    expert = tl.load(IDS + (START + r // K).to(tl.int64) * SI0 + (r % K) * SI1, r < R, other=0)
    owned = (r < R) & (expert // LOCAL == peer)
    within = tl.cumsum(owned.to(tl.int32)) - 1
    tl.store(SLOTS + r, (peer * CAP + within).to(tl.int64), owned)
    tl.store(TOKENS + r, (r // K).to(tl.int64), owned)
    tl.store(COUNTS + peer, tl.sum(owned.to(tl.int32), 0))


@triton.jit(do_not_specialize=['START', 'R'])
def _return_ordinals(IDS, ASC, START: tl.int32, R: tl.int32, K: tl.constexpr,
                     SI0: tl.constexpr, SI1: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    token = (START + r // K).to(tl.int64)
    expert = tl.load(IDS + token * SI0 + (r % K) * SI1, r < R, other=0)
    j = tl.arange(0, BK)
    other = tl.load(IDS + token[:, None] * SI0 + j[None, :] * SI1,
                    (r[:, None] < R) & (j[None, :] < K), other=0)
    ascending = tl.sum(((other < expert[:, None]) & (j[None, :] < K)).to(tl.int32), 1)
    tl.store(ASC + r, ascending.to(tl.int64), r < R)


def can_reuse_tp_inputs(x, indices, probs, world: int, capacity: int) -> bool:
    """Shape/dtype conditions common to every peer holding the replicated TP stream.

    Strides need not agree: kernels read each rank's local layout explicitly.
    All ranks choose the same branch even when the token shards have unequal sizes.
    """
    return (x.is_cuda and not torch.is_grad_enabled() and x.dtype in (torch.bfloat16, torch.float16)
            and indices.dtype in (torch.int32, torch.int64) and probs.dtype == torch.float32
            and x.shape[0] >= world and 0 < indices.shape[1] <= 32
            and (x.shape[0] + world - 1) // world * indices.shape[1] <= 16384
            and world * capacity * max(x.shape[1], 2) < 2**31)


def reuse_tp_inputs(x, indices, probs, *, world: int, rank: int, local_experts: int,
                    capacity: int, padding_expert: int):
    """Recreate exactly the old all-to-all receive buffers from the replicated TP inputs."""
    t, h = x.shape
    k = indices.shape[1]
    start, end = t * rank // world, t * (rank + 1) // world
    r, p = (end - start) * k, world * capacity
    block = triton.next_power_of_2((t + world - 1) // world * k)
    inverse = (torch.empty((p,), dtype=torch.int32, device=x.device) if capacity <= block <= 2048
               else torch.full((p,), -1, dtype=torch.int32, device=x.device))
    rows = torch.empty((p, h), dtype=x.dtype, device=x.device)
    metadata = torch.empty((p, 2), dtype=torch.int32, device=x.device)
    slots = torch.empty(r, dtype=torch.int64, device=x.device)
    tokens, ascending = torch.empty_like(slots), torch.empty_like(slots)
    counts = torch.empty(world, dtype=torch.int32, device=x.device)
    launch_prefix(_expert_input_map, (world,), indices, inverse, t, k, world, rank, local_experts, capacity,
                                *indices.stride(), block,
                                num_warps=16 if (t + world - 1) // world * k > 8192 else 4)
    launch(_expert_payload, (triton.cdiv(p, 32), triton.cdiv(h, 128)),
        x.view(torch.int16), indices, probs.view(torch.int32), inverse, rows.view(torch.int16), metadata,
        p, h, k, local_experts, padding_expert, *x.stride(), *indices.stride(), *probs.stride(), 32, 128, num_warps=4)
    launch_prefix(_return_slots, (world,), indices, slots, tokens, counts, start, r, k, local_experts, capacity,
                            *indices.stride(), triton.next_power_of_2(r), num_warps=16 if r > 8192 else 4)
    launch(_return_ordinals, (triton.cdiv(r, 32),), indices, ascending, start, r, k, *indices.stride(),
                                          triton.next_power_of_2(k), num_warps=4)
    return rows, metadata, slots, tokens, ascending, counts
