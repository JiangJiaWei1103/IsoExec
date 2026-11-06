"""Census: how often FA3's own split-KV heuristic WOULD pick ``num_splits > 1`` on the production shapes.

gqa_sm90 pins ``num_splits=1`` (and compiles split-KV out), so this never changes runtime behavior:
it is a pure-Python port of FA3 e81a70ce's host heuristic (``flash_api_stable.cpp``:
``get_num_splits``/``get_pagedkv_tma``/``get_pack_gqa``, ``heuristics.h``: ``num_splits_heuristic``,
``tile_size.h``: ``tile_size_fwd_sm90``) and of the per-sequence dynamic split of the varlen scheduler
(``flash_prepare_scheduler.cu``: ``prepare_varlen_num_blocks_kernel``), for bf16 SM90 with
``num_splits=0`` (FA3's default "choose for me").

    python -m isoexec.ops.attention.gqa_sm90.tests.split_census_bench [--validate] [--steps-sim]

``--validate`` checks the port against a split-enabled FA3 build's ``get_scheduler_metadata`` (the
pip ``flash_attn_interface`` wheel, when one is installed). ``--steps-sim`` replays a rollout step of
the Qwen3.5-35B-A3B DAPO recipe (2048 requests, 512 concurrent, response lengths matching run
cdz5z7l5's logged mean/std/max) and reports the share of decode steps, and of estimated decode
attention time, that FA3's heuristic would have run with split-KV.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

NUM_SM = 132  # H100 SXM
D = DV = 256  # Qwen3.5-35B-A3B attention head dim
L2_BYTES = 50 * 1024 * 1024  # heuristics.h
L2_PREPARE = 8 * 1024 * 1024  # flash_prepare_scheduler.cu (unused by the split count)
PREPARE_ONE_CTA = 992  # batches per prepare CTA; above it the dynamic split is forced to 1


def tile_fwd_sm90(d: int, dv: int, causal: bool, paged_non_tma: bool) -> tuple[int, int]:
    """``tile_size_fwd_sm90`` (bf16, not local, no softcap): (kBlockM, kBlockN)."""
    if d <= 64:
        if dv == 512:
            return 64, 64
        if dv == 256:
            return 128, 96
        return 192, 128 if (causal or paged_non_tma) else 192
    if d <= 128:
        return 128, 128 if (causal or paged_non_tma) else 176
    if d <= 192:
        return 128, 96 if paged_non_tma else (128 if dv <= 128 else 112)
    return 128, 80


def num_splits_heuristic(total_mblocks, num_sm, num_n_blocks, num_m_blocks, size_one_kv_head, causal, max_splits=128):
    if total_mblocks >= 0.8 * num_sm:
        if size_one_kv_head > L2_BYTES and num_m_blocks >= num_sm * 2 and not causal:
            return min((size_one_kv_head + L2_BYTES - 1) // L2_BYTES, max_splits)
        return 1
    if num_n_blocks <= 4:
        return 1
    max_splits = min(max_splits, num_sm, num_n_blocks)
    eff = []
    for s in range(1, max_splits + 1):
        waves = total_mblocks * s / num_sm
        eff.append(waves / math.ceil(waves))
    best = max(eff)
    for s in range(1, max_splits + 1):
        if eff[s - 1] >= 0.85 * best:
            return s
    return 1


@dataclass(frozen=True)
class Launch:
    """One FA3 forward launch: per-sequence query/kv lengths, heads per rank, paged or packed."""

    q_lens: tuple[int, ...]
    k_lens: tuple[int, ...]
    hq: int
    hk: int
    page_size: int | None  # None: packed THD varlen (trainer)
    d: int = D
    dv: int = DV


def fa3_splits(launch: Launch, num_sm: int = NUM_SM) -> tuple[int, int, int]:
    """``(static upper bound, max per-sequence dynamic split, #sequences with split > 1)`` FA3 would use."""
    max_q, max_k = max(launch.q_lens), max(launch.k_lens)
    causal, local = True, False
    # mha_fwd: a single-row causal call with no window is run as non-causal (except hdim 128 paged).
    if max_q == 1 and not ((64 < launch.d <= 128) and launch.page_size is not None):
        causal = False
    ratio = launch.hq // launch.hk
    paged = launch.page_size is not None
    pagedkv_tma = False
    if paged:
        bm, bn = tile_fwd_sm90(launch.d, launch.dv, causal, False)
        pagedkv_tma = launch.page_size % bn == 0 and max_q * ratio > bm
    non_tma = paged and not pagedkv_tma
    bm, bn = tile_fwd_sm90(launch.d, launch.dv, causal, non_tma)
    # get_num_splits: varlen uses the dynamic scheduler, so it bounds with batch = 1.
    n_blocks = (max_k + bn - 1) // bn
    m_blocks = (max_q * ratio + bm - 1) // bm
    size_one_kv_head = max_k * (launch.d + launch.dv) * 2
    static = num_splits_heuristic(1 * launch.hk * m_blocks, num_sm, n_blocks, m_blocks, size_one_kv_head, causal)
    # get_pack_gqa (after the split count): paged non-TMA or split always packs; varlen q always packs.
    pack = non_tma or static > 1 or launch.hq != launch.hk
    b = len(launch.q_lens)
    if static == 1 or b > PREPARE_ONE_CTA:
        return static, 1, 0
    heads = launch.hk if pack else launch.hq
    per_m = [((q * (ratio if pack else 1)) + bm - 1) // bm for q in launch.q_lens]
    per_n = [(k + bn - 1) // bn for k in launch.k_lens]
    total_blocks = sum(m * n for m, n in zip(per_m, per_n))
    blocks_per_sm = math.ceil(total_blocks * 1.1 * heads / num_sm)
    dyn = [max(min((n + blocks_per_sm - 1) // blocks_per_sm, static), 1) for n in per_n]
    return static, max(dyn), sum(s > 1 for s in dyn)


#: Engine TP=8 (2 query heads over 1 KV head per rank) and trainer TP=4 (4 over 1 gathered head).
ENGINE = dict(hq=2, hk=1)
TRAINER = dict(hq=4, hk=1)


def decode_table(page_size: int = 16):
    rows = []
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512):
        for k in (512, 1024, 2048, 4096, 6144, 8192, 10240):
            st, dyn, nsplit = fa3_splits(Launch((1,) * b, (k,) * b, page_size=page_size, **ENGINE))
            rows.append((b, k, st, dyn, nsplit))
    return rows


def trainer_table():
    """Packed 20480-token microbatches of equal-length sequences (prompt + response) at TP=4."""
    rows = []
    for seq in (256, 512, 1024, 2048, 4096, 8192, 10240, 20480):
        n = max(1, 20480 // seq)
        lens = (seq,) * n
        st, dyn, nsplit = fa3_splits(Launch(lens, lens, page_size=None, **TRAINER))
        rows.append((n, seq, st, dyn, nsplit))
    return rows


def simulate_step(seed: int, *, requests=2048, concurrency=512, mean=3750.0, std=2615.0, max_len=8192,
                  prompt=(80, 400), page_size=16):
    """One rollout step under continuous batching; returns (decode steps, split steps, time, split time).

    Response lengths: a gamma with the logged mean/std, clipped at max_len (the run's max is always
    8192). Decode attention time per step is modelled as proportional to the KV blocks read plus a
    per-launch constant, which is enough to weight long-context tail steps against full-batch steps.
    """
    rng = random.Random(seed)
    shape = (mean / std) ** 2
    scale = std ** 2 / mean
    lens = [min(max_len, max(1, int(rng.gammavariate(shape, scale)))) for _ in range(requests)]
    prompts = [rng.randint(*prompt) for _ in range(requests)]
    queue = list(range(requests))
    running: dict[int, int] = {}
    steps = split_steps = 0
    t = t_split = 0.0
    while queue or running:
        while queue and len(running) < concurrency:
            i = queue.pop(0)
            running[i] = 0
        k_lens = tuple(prompts[i] + g + 1 for i, g in running.items())
        st, dyn, _ = fa3_splits(Launch((1,) * len(k_lens), k_lens, page_size=page_size, **ENGINE))
        cost = 20.0 + sum(k_lens) / 80.0 / NUM_SM  # launch constant + blocks per SM (arbitrary units)
        steps += 1
        t += cost
        if dyn > 1:
            split_steps += 1
            t_split += cost
        for i in list(running):
            running[i] += 1
            if running[i] >= lens[i]:
                del running[i]
    return steps, split_steps, t, t_split


def validate(cases) -> bool:
    import torch
    from flash_attn_interface import get_scheduler_metadata

    ok = True
    for launch in cases:
        b = len(launch.q_lens)
        used = torch.tensor(launch.k_lens, dtype=torch.int32, device="cuda")
        cu = torch.zeros(b + 1, dtype=torch.int32, device="cuda")
        cu[1:] = torch.tensor(launch.q_lens, device="cuda").cumsum(0)
        meta = get_scheduler_metadata(b, max(launch.q_lens), max(launch.k_lens), launch.hq, launch.hk, launch.d, used,
                                      qkv_dtype=torch.bfloat16, headdim_v=launch.dv, cu_seqlens_q=cu,
                                      page_size=launch.page_size, causal=True, num_splits=0)
        theirs = int(meta[:b].max())
        mine = fa3_splits(launch)[1]
        ok &= theirs == mine
        if theirs != mine:
            print(f"  MISMATCH b={b} k={max(launch.k_lens)} page={launch.page_size}: FA3 {theirs}, port {mine}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--steps-sim", action="store_true")
    parser.add_argument("--page-size", type=int, default=16)
    args = parser.parse_args()
    print(f"Engine decode, TP=8 (hq=2, hk=1, d=256), page {args.page_size}, {NUM_SM} SMs, num_splits=0:")
    print(f"{'batch':>6} {'seqlen_k':>9} {'static':>7} {'dyn_max':>8} {'seqs>1':>7}")
    for row in decode_table(args.page_size):
        print(f"{row[0]:>6} {row[1]:>9} {row[2]:>7} {row[3]:>8} {row[4]:>7}")
    print("\nTrainer THD varlen, TP=4 (hq=4, hk=1, d=256), 20480-token packs of equal sequences:")
    print(f"{'seqs':>6} {'seqlen':>9} {'static':>7} {'dyn_max':>8} {'seqs>1':>7}")
    for row in trainer_table():
        print(f"{row[0]:>6} {row[1]:>9} {row[2]:>7} {row[3]:>8} {row[4]:>7}")
    status = 0
    if args.validate:
        cases = [Launch((1,) * b, (k,) * b, page_size=args.page_size, **ENGINE)
                 for b in (1, 4, 32, 64, 128, 512) for k in (512, 2048, 8192, 10240)]
        cases += [Launch((s,) * (20480 // s), (s,) * (20480 // s), page_size=None, **TRAINER) for s in (256, 512, 1024, 4096)]
        cases += [Launch((1,) * 7, (100, 9000, 300, 5000, 2000, 8000, 64), page_size=args.page_size, **ENGINE)]
        good = validate(cases)
        print(f"\nport vs split-enabled FA3 get_scheduler_metadata on {len(cases)} launches: {'MATCH' if good else 'MISMATCH'}")
        status |= not good
    if args.steps_sim:
        tot = [0, 0, 0.0, 0.0]
        for seed in range(5):
            r = simulate_step(seed, page_size=args.page_size)
            tot = [a + b for a, b in zip(tot, r)]
        print(f"\nRollout-step simulation (5 seeds, 2048 requests, 512 concurrent): {tot[0]} decode steps, "
              f"{tot[1]} ({tot[1] / tot[0]:.1%}) would use split-KV; estimated decode attention time share "
              f"{tot[3] / tot[2]:.1%}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
