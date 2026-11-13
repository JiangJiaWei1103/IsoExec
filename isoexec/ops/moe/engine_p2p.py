"""Read expert terms from symmetric peers, preserving post-FC2 rounding and the existing combine."""

import socket

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from isoexec.ops.collectives.pik_bootstrap import ensure_pik
from isoexec.ops.moe.engine_dispatch import _expert_payload, _return_ordinals, launch, launch_prefix

ensure_pik()
import pik.allreduce as ar  # noqa: E402

MAX_TOKENS = 1024
_ADMIT = {}
_POOLS = {}
_DECLINED = set()


def pool_for(group, device, world, hidden, top_k, *, wire_bf16=False):
    """Admit only one-host P2P groups; reserve a bounded buffer before capture."""
    metadata = ar._group_metadata(group)
    if metadata is None or metadata.world != world:
        return None
    identity = (metadata.reference, device)
    if identity not in _ADMIT:
        if torch.cuda.is_current_stream_capturing():
            return None
        hosts = [None] * world
        dist.all_gather_object(hosts, socket.gethostname(), group=group)
        local_ok = (len(set(hosts)) == 1 and torch.cuda.device_count() >= world
                    and torch.cuda.get_device_capability(device) == (9, 0) and ar.p2p_available(group))
        if local_ok:
            local_ok = all(i == device.index or torch.cuda.can_device_access_peer(device.index, i)
                           for i in range(torch.cuda.device_count()))
        _ADMIT[identity] = ar._agree(local_ok, group, device)
    if not _ADMIT[identity]:
        return None
    dtype = torch.bfloat16 if wire_bf16 else torch.float32
    words_dtype = torch.int16 if wire_bf16 else torch.int32
    key = (*identity, hidden, top_k, dtype)
    if key in _DECLINED:
        return None
    n = world * triton.cdiv(MAX_TOKENS, world) * top_k * hidden
    if key not in _POOLS:
        if torch.cuda.is_current_stream_capturing():
            return None
        enough = torch.cuda.mem_get_info(device)[0] >= max(n, 1 << 20) * (2 if wire_bf16 else 4) + (64 << 20)
        if not ar._agree(enough, group, device):
            _DECLINED.add(key)
            return None
    pool = ar._get_sym_pool(_POOLS, key, n, device, group, dtype, ar._SymOutPool)
    if not hasattr(pool, "_peer_words"):
        words = [pool.h_out.get_buffer(i, (pool.cap,), dtype).view(words_dtype) for i in range(world)]
        words += [words[i % world].view(-1) for i in range(world, 8)]
        pool._peer_words = tuple(words)
        pool._staging_words = pool.out.view(words_dtype)
    return pool


@triton.jit(do_not_specialize=["T", "RANK", "CAP"])
def _input_map(IDS, MAP, POSITIONS, COUNTS, T: tl.int32, RANK: tl.int32, CAP: tl.int32,
               K: tl.constexpr, WORLD: tl.constexpr, LOCAL: tl.constexpr,
               SI0: tl.constexpr, SI1: tl.constexpr, BLOCK: tl.constexpr):
    source, owner = tl.program_id(0), tl.program_id(1)
    start, end = T * source // WORLD, T * (source + 1) // WORLD
    r = tl.arange(0, BLOCK)
    expert = tl.load(IDS + (start + r // K).to(tl.int64) * SI0 + (r % K) * SI1,
                     r < (end - start) * K, other=0)
    owned = (r < (end - start) * K) & (expert // LOCAL == owner)
    within = tl.cumsum(owned.to(tl.int32)) - 1
    count = tl.sum(owned.to(tl.int32), 0)
    tl.store(POSITIONS + start * K + r, source * CAP + within, owned)
    if owner == RANK:
        tl.store(MAP + source * CAP + within, start * K + r, owned)
        if BLOCK <= 2048:
            tl.store(MAP + source * CAP + r, -1, (CAP <= BLOCK) & (r >= count) & (r < CAP))
    if source == RANK:
        tl.store(COUNTS + owner, count)


def inputs(x, indices, probs, *, world, rank, local_experts, capacity, padding_expert):
    t, h = x.shape
    k = indices.shape[1]
    p = world * capacity
    block = triton.next_power_of_2(triton.cdiv(t, world) * k)
    inverse = (torch.empty((p,), device=x.device, dtype=torch.int32) if capacity <= block <= 2048 else
               torch.full((p,), -1, device=x.device, dtype=torch.int32))
    positions = torch.empty(t * k, device=x.device, dtype=torch.int32)
    ascending = torch.empty(t * k, device=x.device, dtype=torch.int64)
    counts = torch.empty(world, device=x.device, dtype=torch.int32)
    rows = x.new_empty(p, h)
    metadata = torch.empty((p, 2), device=x.device, dtype=torch.int32)
    launch_prefix(_input_map, (world, world), indices, inverse, positions, counts, t, rank, capacity,
                  k, world, local_experts, *indices.stride(), block,
                  num_warps=16 if block > 8192 else 4)
    launch(_expert_payload, (triton.cdiv(p, 32), triton.cdiv(h, 128)),
           x.view(torch.int16), indices, probs.view(torch.int32), inverse, rows.view(torch.int16), metadata,
           p, h, k, local_experts, padding_expert, *x.stride(), *indices.stride(), *probs.stride(), 32, 128,
           num_warps=4)
    launch(_return_ordinals, (triton.cdiv(t * k, 32),), indices, ascending, 0, t * k, k,
           *indices.stride(), triton.next_power_of_2(k), num_warps=4)
    return rows, metadata, positions, ascending, counts, inverse


@triton.jit
def _weight_after_fc2(root, probability):
    rounded = root.to(tl.bfloat16).to(tl.float32)
    prob = probability.to(tl.bfloat16).to(tl.float32)
    prob = tl.broadcast_to(prob, rounded.shape)
    product = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                       args=[rounded, prob], dtype=tl.float32, is_pure=True, pack=1)
    return product.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["P"])
def _stage(SRC, PERM, DST, ROUTES, PROBS, P: tl.int32, H: tl.constexpr,
           USE_ROUTES: tl.constexpr, WEIGHT: tl.constexpr, WIRE_BF16: tl.constexpr, PROB_STRIDE: tl.constexpr,
           BR: tl.constexpr, BH: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BH + tl.arange(0, BH)
    dest = tl.load(PERM + row, row < P, other=0).to(tl.int64)
    live = row < P
    if USE_ROUTES:
        live = live & (tl.load(ROUTES + dest, row < P, other=-1) >= 0)
    bits = tl.load(SRC + row[:, None] * H + col[None, :], live[:, None] & (col[None, :] < H), other=0)
    if WEIGHT:
        probability = tl.load(PROBS + dest * PROB_STRIDE, live, other=0)
        value = _weight_after_fc2(bits.to(tl.float32, bitcast=True), probability[:, None])
        if WIRE_BF16:
            # The helper already rounded to BF16 before widening. Store those
            # same 16 bits; the peer restores the original FP32 term exactly.
            bits = value.to(tl.bfloat16).to(tl.int16, bitcast=True)
        else:
            bits = value.to(tl.int32, bitcast=True)
    tl.store(DST + dest[:, None] * H + col[None, :], bits, live[:, None] & (col[None, :] < H))


@triton.jit(do_not_specialize=["R"])
def _gather(P0, P1, P2, P3, P4, P5, P6, P7, IDS, POS, ASC, OUT, TOKENS, COMBINE_ROWS, R: tl.int32,
            H: tl.constexpr, K: tl.constexpr, LOCAL: tl.constexpr, WORLD: tl.constexpr,
            SI0: tl.constexpr, SI1: tl.constexpr, WIRE_BF16: tl.constexpr, BR: tl.constexpr, BH: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BH + tl.arange(0, BH)
    expert = tl.load(IDS + (r // K).to(tl.int64) * SI0 + (r % K) * SI1, r < R, other=0)
    owner = expert // LOCAL
    peer = tl.where(owner == 0, P0, P1)
    if WORLD > 2:
        peer = tl.where(owner == 2, P2, tl.where(owner == 3, P3, peer))
    if WORLD > 4:
        peer = tl.where(owner == 4, P4, tl.where(owner == 5, P5, peer))
        peer = tl.where(owner == 6, P6, tl.where(owner == 7, P7, peer))
    slot = tl.load(POS + r, r < R, other=0).to(tl.int64)
    ordinal = tl.load(ASC + r, r < R, other=0)
    dest = (r // K) * K + ordinal
    bits = tl.load(peer[:, None] + slot[:, None] * H + col[None, :],
                   (r[:, None] < R) & (col[None, :] < H), other=0)
    if WIRE_BF16:
        bits = bits.to(tl.bfloat16, bitcast=True).to(tl.float32).to(tl.int32, bitcast=True)
    tl.store(OUT + dest[:, None] * H + col[None, :], bits, (r[:, None] < R) & (col[None, :] < H))
    if tl.program_id(1) == 0:
        tl.store(TOKENS + dest, (r // K).to(tl.int64), r < R)
        tl.store(COMBINE_ROWS + r, r, r < R)


def return_terms(rows, permutation, positions, ascending, indices, *, pool, world, local_experts,
                 row_routes=None, probabilities=None):
    p, h = rows.shape
    t, k = indices.shape
    handle = pool.h_out
    wire_bf16 = pool.out_dtype == torch.bfloat16
    if wire_bf16 and probabilities is None:
        raise ValueError("BF16 peer storage requires post-FC2 BF16 weighting")
    launch(_stage, (triton.cdiv(p, 32), triton.cdiv(h, 128)), rows.view(torch.int32), permutation,
           pool._staging_words, row_routes if row_routes is not None else permutation.view(-1),
           probabilities if probabilities is not None else rows.view(torch.int32),
           p, h, row_routes is not None, probabilities is not None, wire_bf16,
           probabilities.stride(0) if probabilities is not None else 1, 32, 128,
           num_warps=4, enable_fp_fusion=False)
    handle.barrier()
    # Distinct tensor views keep argument rebinding unambiguous for unused peers.
    peers = pool._peer_words
    out = rows.new_empty(t * k, h)
    tokens = torch.empty(t * k, device=rows.device, dtype=torch.int64)
    combine_rows = torch.empty((t, k), device=rows.device, dtype=torch.int32)
    launch(_gather, (triton.cdiv(t * k, 32), triton.cdiv(h, 128)), *peers, indices, positions, ascending,
           out.view(torch.int32), tokens, combine_rows, t * k, h, k, local_experts, world,
           *indices.stride(), wire_bf16, 32, 128, num_warps=4)
    # A captured graph can contain an odd number of MoE calls. Explicitly wait
    # for all peer reads before allowing any rank to overwrite the same buffer
    # on the next call or replay; Python-side double buffering is insufficient.
    handle.barrier()
    return out, tokens, combine_rows
