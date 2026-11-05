> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# Blackwell (SM100) MoE CUDA kernels

The routed mixture on B200: router, dispatch plan, FC1 with a fused GLU epilogue, FC2 with
fixed K segments and a balanced rounded tree, and a gather-combine. Raw CUDA and inline PTX
plus `cute`/`cutlass` instruction wrappers for tcgen05, TMA, mbarriers and the TMEM allocator;
no CUTLASS collective, no Triton, no vLLM, no SGLang.

```python
import torch
from isoexec.ops.moe.moe_sm100 import ops

with torch.no_grad():
    y = ops.routed_forward(x, router_w, gate_up, down, top_k=8)          # the whole routed forward
    # or stage by stage, the way moe_sm90 exposes it:
    logits = ops.route_score(x, router_w)
    indices, probs = ops.route_mechanics(logits, 8)
    plan = ops.route(indices, num_experts)
    gx, gp = ops.dispatch(x, probs, plan)
    h = ops.fc1_glu(gx, gate_up, plan.grouped, gp)
    rows = ops.fc2(h, down, plan.grouped, leaves=8)
    y = ops.combine(rows, plan, dtype=x.dtype)
```

Inputs are `x[T,H]`, `gate_up[E,2I,H]`, `down[E,H,I]` in BF16 or FP16 and `router_w[E,H]` in
the same dtype. `top_k` is a power of two in `[1, min(32, E)]`. `leaves` is 1, 2, 4 or 8 and
every K segment must be a positive multiple of 64. These are forward primitives: a
differentiable call raises instead of silently dropping gradients.

**Status. See the development record below (round 6, digest `04c93a60df445289`, 232 battery checks) for the current state; the paragraph below and the Round five section describe the earlier digest `faff866c9015e1db`.**

**Status (earlier digest).** The determinism relations are gated on a B200 — **216 battery checks and 35 collected
tests, 0 failures**, every phase on an uncontaminated lease against one kernel digest
(`faff866c9015e1db`; see "Round five" and the battery table). Against FlashInfer's Blackwell fused
MoE the whole routed forward is, on the **28-row RL matrix** ({qwen35, glm47} x EP1/EP8 x
T = 256..16384): **25 rows at or below 1.000 and three above it, all Qwen EP1 at T = 256 / 512 / 1024
(1.061 / 1.055 / 1.055x; flipped 1.065 / 1.054 / 1.057)**; range 0.59x-1.06x; GLM 0.59x-0.87x; Qwen EP8
0.84x-0.999x. On the ten bringup rows 0.56x-1.07x (Qwen T = 128 is 1.066x). The remaining
loss is FC2's per-work-item cost at thin experts (our two GEMMs are 47-50 us behind FlashInfer's at
those rows); see "Round five" for the decomposition and the one acceptance rule breached (a GLM
EP8 regression from the new `BN = 128` rule).

That is from 0.60x–1.11x one round ago, 0.62x–1.38x the round before and 1.12x–2.36x the one before
that, and the whole of the difference is still scheduling: **not one rounding point, segment
boundary, tree or comparison moved, and the battery says so bitwise at every geometry.** This round
is the router treated as a GEMM plus the dispatch plan's serial chains, and there are six items:

* **The router's register tile is the lever, and it is a ladder now.** Every score tile stages fp32
  and reads `float4`, so one four-element `h` group costs `4·(TM+TN)` SM cycles of the 128 B/clk
  shared pipe against `TM·TN` cycles of FFMA: a **4×4 thread tile is LSU-bound by 2x and its ceiling
  is half the machine's FMA rate**, which is where the previous round's 64×32 tile sat — 294 µs at
  Qwen's 8192-token row against a 252 µs LSU bound and a 126 µs FFMA floor, i.e. 86 % of the bound
  it was built into. The counter-pressure is that the warps available are `outputs/(32·TM·TN)`,
  fixed by the geometry, so a wider tile buys pipe headroom and sells latency cover. Six shapes now
  ladder from 2×2 to 8×4 and the crossovers are measured, not derived: **`route_score` fell 294 →
  260 µs at Qwen T = 8192 (an 8×4 tile) and 70 → 57 at GLM T = 2048 (a 4×2 one)**, and at Qwen
  T = 8192 the router *stage* is now **0.96x of the baseline's**, the first geometry where this
  package's router has been ahead.
* **`route_mechanics` holds the lane's keys in registers across the K argmax rounds.** The scan had
  a runtime trip count and re-read the whole logits row from L2 at every round; `E/32` independent
  coalesced loads once, then register compares, took it **32.99 → 14.14 µs at Qwen T = 8192** and
  9.7 → 4.7 at T = 128, with no comparison and no tie rule moved.
* **One latent fault, found by the round-four review and free to fix.** `score_thread_kernel`'s
  vector predicate tested `H % 8` and both row strides but **not the 16-byte alignment of the two
  base pointers**, which the tile kernel has tested from the start: a sliced view whose data pointer
  is 8 bytes in — which `ops.route_score` admits, because it only requires `stride(1) == 1` — took
  the `uint4` path and faulted. Exactly the class of item round two found in `gather_kernel`. Two
  comparisons, once per thread, outside the loop. It is why this round has two digests and why the
  whole battery was earned twice.
* **The dispatch plan's three serial chains.** `emit_ordered_chunk` walked a 1024-route block on
  **one warp** and read each token's expert ids from **global** memory inside that walk, although
  1024 is a whole number of tokens and they are already in shared; `bases_kernel`'s per-expert walk
  over the block histogram was a load-store-add chain of up to 64 L2 latencies because the loads and
  the stores are the same array. Eight sub-chunk warps, the shared read and a sixteen-wide staged
  walk took `emit` **19.4 → 5.9 µs**, `bases` **10.1 → 6.0** and the fused decode plan
  **19.9 → 7.3 µs at Qwen T = 128**, which was that row's largest non-GEMM stage.
* **`combine` templated on `topk`**, so every slot's `float4` is in flight before the first add.
  GLM's `k = 4` fell straight through the previous round's four-wide block into the scalar tail and
  paid three serial latencies: **54.8 → 48.1 µs at GLM T = 8192** and 14.8 → 12.3 at T = 2048. Qwen's
  `k = 8` was already four-wide and did not move.
* **Eleven things were built, gated, measured and rejected, and they are the round's most useful
  evidence.** Six of them are the shapes and depths the arithmetic or a review said should win: the
  8×8 register tile at three block shapes (beaten by 8×4 at every one, and the 128×128 one is the
  worst shape measured), a prefetch distance of three at five shapes (null everywhere and 12 % worse
  at the row that matters), a 64-thread 8×4 tile at two occupancy targets, an 8×4 tile with two
  h-groups in flight, and a one-warp-per-block 4×4 tile. Five more are the two obvious levers on the
  one-thread-per-output shape at Qwen T = 128 — twice the operand bytes in flight (null) and four
  warps a block instead of one (+11 %) — plus an unrolled staging-set index. **Every one was reverted
  and the digest restored byte-for-byte after each**; "Rejected variants" carries each with its
  numbers, and the round-four review section says which of its own predictions they refuted.

Earlier rounds, for the record: FC2's segment-group accumulator generations (`G = 2`, −24 to −29 % of
the stage) and its sixteen-warp epilogue under a host rule; the fp32 router GEMM itself (603 µs →
113 µs at Qwen T = 2048); FC1's and FC2's epilogues; FC1's narrow-tile rule; the dispatch gather's
grid. Three hygiene items the schedule reviews found are closed and recorded in "Remaining gaps": a
**latent race** on the `tcgen05.alloc` sentinel, a **spill** with two independent causes, and a
**latent misaligned access** in the gather's vector path. Every source change retires the digest,
which is why this is a new one and why the whole battery — not only the phases a change could reach
— was re-earned against it.

Forward only, no fp8, no collective transport; `moe.expert_mlp` resolves on sm100 through
`integration.py` and the other four seams need `ops/moe/resolve.py` keyed on the arch. "Remaining
gaps" is the part of this file to read first if you are deciding whether to depend on it.

## Round five: the production RL matrix

Receipts: `results.json` (28 RL rows plus the 10 bringup rows, table order), `results-flipped-order.json`
(the 28 RL rows with provider order inverted); the previous ten-row files are kept as
`results-round4.json` / `results-round4-flipped.json`. Everything below is digest
`faff866c9015e1db` (`_extension.profile_digest()`), taken one row per lease on the GPU UUID named,
both providers in one lease, 10 CUPTI samples, NVML thermal gate on; **every one of the 66 row leases
was thermally clean (max 30 C, no reduced or throttled clock) and its clock witness comparable**.
Raw per-row files and lease reports are in the session scratch `rl6/` (`r-*.json`, `f-*.json`,
`lease-r-*`, `lease-f-*`). Numbers labelled "round 5's earlier digest" are `f4ecfb88` from `rl/results-rl.json`.

**Shard construction and its caveat.** Rows are {qwen35, glm47} x {EP1, EP8} x T in
{256 .. 16384} (T is the global step batch). `bench_moe_sm100.shard()`: EP8 runs `E/8` whole experts
(32 / 8), `T/8` tokens, same `top_k` and `I`; both providers run the identical shard, so rows per
expert equal the EP1 row at the same T. **The EP row's `route` column is a shard-scaled router
(`T/8 x E/8`), not production's (`T/tp` tokens over all `E`); read a rank's router cost off the EP1
rows.** Four bringup rows (qwen35 and glm47 at T = 2048 and 8192, EP1) are the same row as the RL
EP1 rows and were not measured twice.

**Acceptance (plan section 3): 25 of 28 RL rows pass** (table <= 1.000 and flipped <= 1.020). The three
that do not are **Qwen EP1 T = 256 / 512 / 1024** (1.061 / 1.055 / 1.055 table, 1.065 / 1.054 / 1.057
flipped). Worst row 1.061 table, 1.065 flipped; no row above 1.10 either way. One rule is
breached, reported below: GLM rows rising more than 3 % over round 5's earlier digest (EP8 T = 256
+3.6 %, T = 2048 +3.5 %).

Per-stage medians (microseconds of kernel time), ours against FlashInfer's (route, dispatch, experts,
total), ratio in the table lease, ratio in the flipped lease, and the GEMM-vs-GEMM split (our
`fc1+fc2` against FlashInfer's `GemmUniversal` launches alone, from its `kernels_us`):

| model | EP | T | route | dispatch | fc1 | fc2 | combine | ours | FI route | FI dispatch | FI experts | FI total | ratio | flipped | fc1+fc2 vs FI GEMMs | vs round-5 digest f4ec | UUID | thermal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35 | 1 | 256 | 50.8 | 13.3 | 168.7 | 155.1 | 5.4 | 392.8 | 46.2 | 5.1 | 319.0 | 370.3 | 1.061 | 1.065 | 323.8 vs 275.7 (+48.0) | -0.3% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 1 | 512 | 54.8 | 17.6 | 171.4 | 155.1 | 8.4 | 407.9 | 48.6 | 5.1 | 332.9 | 386.6 | 1.055 | 1.054 | 326.5 vs 279.5 (+47.0) | -1.3% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 1 | 1024 | 74.7 | 21.0 | 177.6 | 159.3 | 13.7 | 446.5 | 59.0 | 5.4 | 358.9 | 423.3 | 1.055 | 1.057 | 336.9 vs 286.8 (+50.1) | -0.7% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 1 | 2048 | 99.4 | 25.5 | 187.5 | 167.6 | 25.7 | 505.5 | 85.6 | 5.5 | 415.0 | 506.6 | 0.998 | 1.001 | 355.1 vs 303.4 (+51.7) | -0.3% | 087b0f09 | 27C ok/ok/comp |
| qwen35 | 1 | 4096 | 149.7 | 38.1 | 217.4 | 256.8 | 48.8 | 710.8 | 139.5 | 6.4 | 573.5 | 719.0 | 0.989 | 0.990 | 474.1 vs 372.9 (+101.2) | +0.0% | 087b0f09 | 27C ok/ok/comp |
| qwen35 | 1 | 8192 | 261.9 | 72.6 | 279.9 | 445.1 | 93.0 | 1152.8 | 261.8 | 9.5 | 925.1 | 1196.1 | 0.964 | 0.963 | 725.0 vs 549.4 (+175.7) | -0.3% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 1 | 16384 | 454.8 | 158.1 | 451.6 | 795.8 | 178.2 | 2038.3 | 500.4 | 15.7 | 1648.7 | 2166.3 | 0.941 | 0.942 | 1247.4 vs 926.0 (+321.5) | -0.4% | ef5a8300 | 27C ok/ok/comp |
| qwen35 | 8 | 256 | 26.7 | 8.7 | 35.4 | 24.6 | 3.0 | 98.4 | 24.3 | 7.7 | 85.3 | 117.4 | 0.839 | 0.843 | 60.0 vs 52.0 (+8.0) | +0.6% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 8 | 512 | 26.7 | 9.5 | 35.8 | 24.6 | 3.1 | 99.6 | 25.7 | 7.7 | 84.6 | 117.9 | 0.844 | 0.844 | 60.3 vs 51.3 (+9.0) | -0.5% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 8 | 1024 | 27.0 | 10.3 | 36.7 | 25.5 | 3.2 | 102.6 | 24.6 | 8.0 | 88.6 | 121.1 | 0.848 | 0.852 | 62.1 vs 52.7 (+9.4) | -0.0% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 8 | 2048 | 27.0 | 13.0 | 39.2 | 26.6 | 4.4 | 110.2 | 25.3 | 8.2 | 93.3 | 126.9 | 0.868 | 0.864 | 65.8 vs 54.2 (+11.6) | -4.3% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 8 | 4096 | 29.7 | 17.2 | 52.9 | 40.4 | 6.9 | 147.2 | 24.8 | 8.2 | 115.0 | 147.9 | 0.996 | 0.999 | 93.4 vs 65.3 (+28.1) | -0.1% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 8 | 8192 | 41.2 | 20.4 | 54.4 | 62.7 | 11.7 | 190.9 | 25.5 | 8.4 | 157.2 | 191.0 | 0.999 | 0.998 | 117.1 vs 88.8 (+28.3) | +0.2% | ef5a8300 | 26C ok/ok/comp |
| qwen35 | 8 | 16384 | 53.5 | 25.0 | 68.1 | 105.2 | 25.7 | 278.0 | 46.5 | 7.2 | 236.4 | 290.1 | 0.958 | 0.958 | 173.2 vs 131.7 (+41.5) | -1.5% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 256 | 28.3 | 10.2 | 111.9 | 73.5 | 3.7 | 227.6 | 26.8 | 8.4 | 235.5 | 270.5 | 0.841 | 0.841 | 185.5 vs 184.3 (+1.2) | +0.5% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 512 | 41.0 | 13.1 | 113.7 | 73.9 | 5.0 | 247.3 | 27.6 | 8.2 | 252.7 | 288.5 | 0.857 | 0.866 | 187.6 vs 187.4 (+0.2) | -1.8% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 1024 | 51.6 | 17.0 | 128.1 | 93.8 | 7.5 | 298.5 | 48.0 | 6.9 | 290.4 | 345.3 | 0.864 | 0.863 | 221.9 vs 214.4 (+7.5) | +0.9% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 2048 | 56.5 | 20.5 | 155.2 | 126.0 | 12.4 | 370.5 | 48.8 | 5.6 | 386.6 | 440.7 | 0.841 | 0.838 | 281.1 vs 286.0 (-4.8) | -2.4% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 4096 | 76.0 | 25.6 | 204.1 | 203.2 | 24.4 | 533.8 | 58.6 | 6.5 | 576.6 | 641.7 | 0.832 | 0.836 | 407.4 vs 419.1 (-11.7) | -2.2% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 8192 | 105.2 | 40.7 | 328.3 | 352.2 | 48.1 | 875.6 | 88.9 | 9.6 | 936.2 | 1034.6 | 0.846 | 0.842 | 680.5 vs 656.3 (+24.2) | -1.4% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 1 | 16384 | 154.0 | 81.7 | 605.9 | 632.2 | 93.8 | 1567.8 | 137.5 | 15.7 | 1693.2 | 1846.3 | 0.849 | 0.849 | 1238.0 vs 1179.5 (+58.6) | -2.2% | ef5a8300 | 30C ok/ok/comp |
| glm47 | 8 | 256 | 27.9 | 7.9 | 28.1 | 16.8 | 2.4 | 83.2 | 39.3 | 8.2 | 93.3 | 140.7 | 0.591 | 0.591 | 44.8 vs 49.0 (-4.2) | +3.6% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 8 | 512 | 27.6 | 8.4 | 28.3 | 17.0 | 2.5 | 83.7 | 41.2 | 8.1 | 88.6 | 137.5 | 0.609 | 0.607 | 45.3 vs 45.1 (+0.2) | +2.3% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 8 | 1024 | 27.6 | 9.2 | 29.0 | 17.2 | 3.1 | 86.0 | 23.6 | 7.9 | 90.4 | 122.0 | 0.705 | 0.702 | 46.2 vs 44.5 (+1.6) | +0.3% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 8 | 2048 | 27.7 | 9.6 | 36.9 | 26.8 | 3.4 | 104.8 | 24.2 | 8.1 | 102.0 | 134.4 | 0.780 | 0.780 | 63.8 vs 51.0 (+12.8) | +3.5% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 8 | 4096 | 28.1 | 12.2 | 57.4 | 36.0 | 4.9 | 138.7 | 24.7 | 8.2 | 126.0 | 159.0 | 0.872 | 0.866 | 93.4 vs 66.3 (+27.2) | -1.1% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 8 | 8192 | 28.3 | 16.9 | 52.0 | 47.8 | 7.2 | 152.5 | 24.8 | 8.4 | 171.5 | 204.9 | 0.744 | 0.750 | 99.7 vs 97.8 (+1.9) | -2.7% | ef5a8300 | 26C ok/ok/comp |
| glm47 | 8 | 16384 | 33.0 | 20.0 | 82.9 | 88.5 | 12.0 | 236.6 | 41.9 | 7.0 | 259.5 | 307.8 | 0.769 | 0.767 | 171.4 vs 160.1 (+11.3) | -0.8% | ef5a8300 | 26C ok/ok/comp |

**Why the three rows above 1.00 lose** (decomposition of the table lease, ours minus FlashInfer):

| row | gap | route | dispatch | fc1+fc2 vs FI GEMMs | FI activation+expand+finalize+copies | combine |
|---|---|---|---|---|---|---|
| qwen35 EP1 T=256 | +22.5 | +4.6 | +8.2 | +48.0 | ~43 (inside FI `experts`) | ours 5.4 |
| qwen35 EP1 T=512 | +21.3 | +6.2 | +12.5 | +47.0 | ~53 | ours 8.4 |
| qwen35 EP1 T=1024 | +23.2 | +15.7 | +15.6 | +50.1 | ~72 | ours 13.7 |

The cause is the FC2 per-work-item cost at thin experts: FC2 is 155.1 / 155.1 / 159.3 us at
T = 256 / 512 / 1024 (8192 items, flat in T) and our two GEMMs are 47-50 us behind FlashInfer's two.
FlashInfer's separate activation, expand, finalize and copies buy back ~43-72 us of that, and what is
left is the router (+5 to +16) and the dispatch plan (+8 to +16: the plan's launch floors against
FlashInfer's single expand kernel). Qwen T = 2048 is level (0.998 / 1.001). GLM is 0.83-0.87 at EP1
and 0.59-0.87 at EP8; its two GEMMs are within -12 to +59 us of FlashInfer's (ahead through T = 4096 at EP1, behind 24-59 us at T = 8192-16384, where the router and the GEMM roof dominate).

**The ten bringup rows** (EP1, once, no flip):

| model | T | ours (µs) | spread | flashinfer (µs) | spread | ratio | order | GPU UUID | max temp / clock |
|---|---|---|---|---|---|---|---|---|---|
| qwen35 | 1 | 46.3 | 45.9–46.9 | 82.5 | 81.9–83.2 | **0.560x** | ours/flashinfer | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| qwen35 | 32 | 244.4 | 243.2–249.8 | 245.8 | 243.8–246.6 | **0.994x** | flashinfer/ours | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| qwen35 | 128 | 369.7 | 367.5–377.0 | 346.7 | 343.5–354.7 | **1.066x** | ours/flashinfer | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| qwen35 | 2048 | 505.5 | 504.0–519.2 | 506.6 | 504.2–511.3 | **0.998x** | flashinfer/ours | `087b0f09-0d22-7908-e4cb-bb49fd81a455` | 27 C, ok |
| qwen35 | 8192 | 1152.8 | 1149.6–1171.8 | 1196.1 | 1192.5–1218.3 | **0.964x** | flashinfer/ours | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| glm47 | 1 | 55.8 | 55.6–57.0 | 90.5 | 89.5–91.4 | **0.617x** | flashinfer/ours | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| glm47 | 32 | 165.6 | 165.0–168.2 | 219.8 | 215.2–221.0 | **0.753x** | ours/flashinfer | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| glm47 | 128 | 170.4 | 169.6–173.8 | 219.5 | 218.2–220.8 | **0.777x** | flashinfer/ours | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| glm47 | 2048 | 370.5 | 369.2–379.3 | 440.7 | 437.9–445.3 | **0.841x** | flashinfer/ours | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |
| glm47 | 8192 | 875.6 | 873.7–886.9 | 1034.6 | 1029.4–1040.6 | **0.846x** | flashinfer/ours | `ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | 26 C, ok |

**GLM rise over round 5's earlier digest.** EP8 T = 256 (+3.6 %) and T = 2048 (+3.5 %) rise more than
the 3 % the plan allows. T = 256 is noise-scale (+2.9 us of +1.3 route, +0.5 fc2, +0.4 dispatch, on a
different device than round 5's); **T = 2048 is real and is the `BN = 128` rule**: a diagnostic A/B
after the matrix (`rl6/ab-c8x.json`, GPU `...ebe11acc`, clean) puts FC2 at `BN = 128` against 64
at GLM EP8 T = 256 / 512 / 1024 / 2048 / 4096 at +1.3 / -0.8 / -2.3 / **+15.7** / **+7.6** %. The
adoption A/B's six rows did not include EP8 T = 2048 or 4096, which are where the tile loses (few
work items: ~240 and ~370 against 148 SMs). The fix the data suggests is an item-count floor on the
rule; it was NOT applied because it retires the digest and forces the whole battery and matrix to
be re-earned, and the plan fixes the adoption rule. Recorded under "Remaining gaps".

### Fable schedule review, round five (scoreboard)

Key correction: FlashInfer's `experts` column bundles `doActivation`, `expandInputRows`,
`finalizeMoeRouting`, three copies and a prefix sum, so the GEMM-vs-GEMM gap is 47-61 us at Qwen EP1
T <= 2048, FC2 alone 55-70 behind; dispatch plus combine are ahead; the combine is not a lever
(the table above confirms: +48.0 / +47.0 / +50.1 / +51.7 us GEMM-vs-GEMM). Its items, against what
was measured:

| item | verdict | evidence |
|---|---|---|
| 1a `STAGES = 9` at 16 epilogue warps | **refuted** (round 5 A/B `rl/ab-stages.json`, FC2 +0.6..+3.5 % EP1, +13 % EP8 T=4096, +9 % T=8192); the source still shipped it by default and this round reverted it (C1) | Little's-law model A is false at 16 warps |
| 1b `kChunk = 16` | mixed (-2 % / +2 %), reverted in round 5 | `rl/ab-chunk.json` |
| 1c..1f (`cvt` pairs, role-split epilogue, 32-row plan) | not built (plan section 4) | - |
| 1e `G = 4` at `BN = 128` | **built and rejected by its rule**, FC2 -3.6 / -3.8 / -5.6 % at Qwen EP1 T = 256/512/1024 (needs -5 % at each), +11.3 % Qwen EP8 T=4096 | `ab-c7.json`; but -18.7 % at GLM EP1 T=2048, see gaps |
| 2 cold-L2 router prefetch | **built and rejected by its rule**: route -11.0 / -6.6 / -15.5 / -4.3 % at four rows but +4.3 % Qwen EP1 T=4096 and +2.2 % GLM EP1 T=8192 | `ab-c5b.json` |
| 3 fused plan cap + memset | cap 2048 endorsed (8192 measured losing in round 5); memset and global-atomic `counts` **removed** (C4c): dispatch -1.4 / -1.5 / -2.0 / -2.2 us | `ab-c4cb.json` |
| narrow FC1 at the shard (C6) | **rejected**: narrow is +35 % at Qwen EP8 T=8192, +79 % at 16384 | `ab-c6.json` |
| 4 16-32K-output router, 5 fuse mechanics into score | not built | - |

### A/Bs this round (one build, one lease, one child process per value; receipts `rl6/ab-*.json`)

| A/B | receipt | numbers | decision |
|---|---|---|---|
| C4c: memset and counts atomics removed, dispatch us vs `rl/ab-stages.json` value 6 (across build and lease) | `ab-c4cb.json` (`lease-ab-c4cb-9.json`, GPU `51c31609`) | qwen EP1 512 16.64 vs 18.03, 1024 19.89 vs 21.41, 2048 25.28 vs 27.30; EP8 4096 15.86 vs 18.10 | **kept** (none worse than +0.5) |
| C5b: `SCOREPREFETCH=1` vs `0`, route us | `ab-c5b.json` (`lease-ab-c5b-1.json`, GPU `087b0f09`) | qwen EP1 256 45.34/50.96, 512 53.58/54.77, 1024 69.70/74.66, 2048 99.57/99.89, 4096 155.30/148.93; EP8 16384 45.74/54.11; glm EP1 512 40.93/40.91, 2048 54.21/56.64, 8192 107.28/104.94 | **rejected**, code and switch deleted (also cost a 24-byte spill in the pinned `tile` shape) |
| C6: `FC1TILE` narrow vs wide, fc1 us | `ab-c6.json` (GPU `51c31609`) | qwen EP8 8192 73.17/54.03, 16384 121.90/68.24; glm EP8 8192 92.30/51.34; qwen EP1 256 208.59/167.95 | **rejected**, formula unchanged |
| C7: `FC2GROUPS` 4 vs 2, fc2 us | `ab-c7.json` | qwen EP1 256 149.79/155.31, 512 149.33/155.26, 1024 150.69/159.68, 2048 164.69/167.57, 8192 466.58/445.63; EP8 4096 44.40/39.90, 8192 66.54/61.66; glm EP1 2048 107.52/132.29 | **rejected**, path deleted |
| C8: `FC2BN` 128 vs 64, fc2 us | `ab-c8.json` | glm EP1 512 73.95/74.64, 2048 126.69/132.29, 8192 352.19/371.98, 16384 632.05/667.69; EP8 8192 48.13/50.82, 16384 89.10/89.76 | **adopted** as `BN = 128 iff leaves == 8 && atoms >= 2` (4 of 6 rows >= 3 %); see the breach above |
| C8 diagnostic (post hoc) | `ab-c8x.json` | glm EP8 256 16.80/16.59, 512 17.02/17.17, 1024 17.14/17.54, 2048 26.98/23.31, 4096 36.03/33.47 | evidence for the item-count floor gap |

Other shipped changes: C1 (9-stage FC2 default reverted; `fc2_stages_override` deleted), C2 (one
accumulator arrival per warp unconditionally; `WARPARR` template parameter and `FC2ARRIVE` deleted),
C3 (`FC2BN = 32` branch deleted), C5c (`mechanics` `EPL = 1` at `E = 32`, so the EP8 Qwen shard takes the
register-key path), C4b (dispatch phase gates the 1024-thread fused band with `(400, 64, 4)`).

### Raw projection scheduling experiments

Single-segment raw FC1/FC2 projections benefited from 256-column tiles when the output width is divisible by 256. This halves instruction and repeated A-load overhead per output relative to 128-column tiles, while preserving the ascending K chain and one rounding per column. Paired independent accumulators were bitwise compatible but slower than the wider tile.

Swap-AB experiments made weights the UMMA A operand and tokens the N operand. Two independent 128-row subtiles interleave accumulation for 256 output columns. The retained host rule uses 64 token columns at mean expert occupancy at most 28 and 128 otherwise. Smaller token tiles lost even at low occupancy. Each output still follows its original K chain; scheduling does not change the numerical recipe. Development override switches and model-specific benchmark drivers are not part of this package.

## Numerical contract

The recipe is **`sm100_tcgen05_v1`, arithmetic version 1**. It reproduces the SM90 program's
identity exactly — segment sizes, tree shape, merge operator, every rounding point — and it is
a *different* recipe under a different impl id because one thing genuinely changes.

**What is the same as SM90, point for point:**

* **Router.** One score program: an ascending fp32 chain over the hidden axis, with a declared
  fused multiply-add that is bitwise a separate multiply and add for 16-bit operands (see the
  execution design). Selection is `K` exact argmax rounds ordered by
  (score descending, expert id ascending), NaN canonicalised to `-inf` so it can never win, and
  selected experts excluded by an integer test rather than by poisoning the score. The
  selected-set softmax is `amax`, `exp` (CUDA `expf`, *not* `__expf`/`ex2.approx`), a
  power-of-two half-fold sum, and an IEEE correctly-rounded division that does **not** flush
  subnormals (plain `/` under `--prec-div=true --ftz=false`, never `__fdividef` and never
  `div_rn`, which flushes). `top_k` must be a power of two: zero padding a non-power-of-two sum
  would re-associate it. The sigmoid / no-aux program uses the correction bias for **selection
  only** and weights with the unbiased sigmoid scores, renormalised with `+1e-20` and then
  scaled.
* **FC1.** The projection is rounded to the operand dtype. The fused epilogue then rounds SiLU,
  its product with the up projection, and its product with the fp32 routing probability
  *separately*, through CUDA `expf` and `__fdividef` with explicit round-to-nearest multiply and
  conversion (`csrc/numerics.cuh::glu_epilogue`, the same expression `moe_sm90/csrc/chunk_fc1.cuh`
  spells).
* **FC2.** Accumulation resets to zero at every fixed K segment. Each segment result is rounded
  RNE to the operand dtype, promoted to fp32, and merged by the balanced binary tree with
  lower-index subtrees on the left: for eight leaves `((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7))`.
  FC2 writes the fp32 root once; there is no global leaf tensor, no partial-sum workspace and no
  follow-up leaf-reduction launch.
* **Combine.** One fp32 chain over the k slots in canonical slot order — ascending **global**
  expert id, then route slot for ties — with one final conversion. No atomics at any k.
* **Compilation.** `-gencode=arch=compute_100a,code=sm_100a` with `--ftz=false --fmad=false`:
  subnormals preserved, multiply and add rounded separately. That flag pair is shared with the
  SM90 profile and is the reason the two architectures can be compared at all.

**What changes, and why it is a new impl id:**

* **The fp32 accumulation history inside one K segment.** wgmma's K step is 16 and the fp32
  accumulation order inside a tensor-core GEMM follows the instruction, so an SM90 proof does
  not travel to tcgen05 and the registry refuses to pretend it does. Nothing about the segment
  boundaries, the resets, the rounding sites or the trees moves; only the order in which one
  segment's products reach its accumulator.
* **Within-expert row placement is canonical, not unspecified.** SM90 assigns compact expert
  rows with integer atomics and states that within-expert order is unspecified, relying on the
  inverse map and row-invariant GEMMs to make the result independent of it. This package instead
  makes a route's row an **exact integer rank**: its expert's base plus the number of routes with
  the same expert and a lower flat `(token, slot)` index, from a stable counting sort (block
  histogram, exclusive prefix over experts, per-block bases, a prefix over the block's sub-chunks and
  an in-sub-chunk stable rank). No atomic return ever reaches a row index. That is a strengthening,
  not a different program — the output
  bits are the same either way, and `tests/moe_relations_gpu.py` proves both the canonical order
  *and* placement invariance.
* **Legality bound on the segment size.** A K segment must be a multiple of 64 (one 128-byte TMA
  swizzle atom) where SM90 admits multiples of 8. The segment sizes the served models use —
  `I/8` for `I` in `{512, 1536}`, i.e. 64 and 192 — satisfy both, so the segments are the same
  segments.

`moe.route_score` is the one place where this package does **not** match SM90: see
"Remaining gaps".

## Blackwell execution design

Nothing here is copied from the Hopper kernels; their WGMMA tile shapes, 16-token transposed
decode tiles, cooperating row warpgroups, TMA layouts and sync structure are Hopper-specific.

### The grouped GEMM (`csrc/experts.cu`)

One templated `cta_group::1` kernel serves FC1-with-GLU, FC2-with-L-segments and the raw
projection, over `<T, L, GLU, BN, STAGES, NARROW, G>`.

| | FC1 + GLU | FC2, L = 8 | FC2, L ≤ 4 | raw projection |
|---|---|---|---|---|
| row tile (UMMA M) | 128 | 128 | 128 | 128 |
| column tile `BN` (UMMA N) | 128, or **32** when the wide tile would not fill the machine | 64 | 128 | 128 |
| **segment groups `G`** | 1 | **2** | 1 | 1 |
| live TMEM accumulators | 2 (gate, up) | **4** (`L/G`, one per group segment) | L | 1 |
| **accumulator generations** | **2** | **2** | **2** at L ≤ 2, 1 at L = 4 | **2** |
| TMEM columns | 512 / 128 | 512 | 256 (L=1), 512 (L=2), 512 (L=4) | 256 |
| A-fetch box heights | 8 / 32 / 64 / 128, per tile | 8 / 32 / 64 / 128, per tile | same | same |
| operand pipeline stages | 4 / 6 | 6 | 6 | 6 |
| **epilogue warps** | 8 | 8, or **16** where a group's mainloop is too short to hide the chain | 8 | 8 |
| threads (warps) | 384 (12) | 384 (12) or 640 (20) | 384 (12) | 384 (12) |
| dynamic shared memory (bytes) | 197440 / 148544 | 148544 | 197696 / 197568 | 197696 |
| registers, bf16 | 96 / 95 | 94 at 8 warps, 64 at 16 | 41 (L=1), 48 (2), 56 (4) | 41 |
| spills | none | none | none | none |

(`ptxas -v -warn-spills` on every instantiation: no stack frame, no spill stores, no spill loads.
The shared-memory numbers are the `cudaFuncAttributeMaxDynamicSharedMemorySize` this package
requests against Blackwell's 232448-byte ceiling, so every one of these runs one CTA per SM.)

**Two accumulator generations wherever tensor memory has room, and eight epilogue warps where it
does not.** `ops/mm/mm_sm100`'s F3 states the rule — `2 · (live accumulators) · (accumulator width)
≤ 512` is what buys a second generation — and the first version of this kernel had the room at FC1
(both widths) and at FC2 with `L ≤ 2` and never used it, so the UMMA issuer waited `acc_empty` for
tile *i*'s whole epilogue before starting tile *i+1*. With two generations the epilogue of tile *i*
overlaps the mainloop of tile *i+1*: one `gen & 1` on the TMEM column offset and one
`acc_full`/`acc_empty` pair per generation, and an ncu pass at Qwen T = 128 put FC1's
`sm__pipe_tensor_cycles_active` at **42.2 %, from 26.9 %**, with its barrier stall halved.
At `L = 8` eight live accumulators were all 512 columns of tensor memory, so there was nothing to
overlap with, and what was taken instead was **more warps to run the epilogue** — eight, two per
TMEM datapath quarter splitting the column chunks, at 384 threads a CTA (warp 3 was already idle at
256). FC2 at Qwen T = 128 went 303 → 244 µs on that alone. **Segment groups then bought the
generation itself, and they are this round's largest single win**: see below.

**Segment-group generations: the eight-leaf tree is two four-leaf trees, so four accumulators at a
time are enough.** The declared merge is `((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7))`, and its two
subtrees *are* two groups of four segments. `G = 2` runs the item as two groups of four live
accumulators — `2 · 4 · 64 = 512`, so F3's rule holds and **two generations fit** — with the
epilogue keeping group 0's subtree root in registers (`part[4][8]`, 32 floats, constant-indexed so
it is registers and not local memory) and adding group 1's with the tree's own `__fadd_rn`. Same
leaves, same rounding sites, same shape of tree, one more accumulator handoff per item; the
`groups` battery phase proves the two evaluations bit-identical at four geometries.
What it buys is that group *g+1*'s mainloop overlaps group *g*'s epilogue, which is the thing round
two's two failed experiments said was missing: doubling the epilogue warps was worth 19 % while
removing three quarters of the epilogue's arithmetic was worth nothing, so the cost was the
epilogue's **serialized latency**, not its work — and the fix for a serialized latency is to run it
beside something. Measured, one build, one lease, ten CUPTI samples each, FC2 stage:

| row | `G = 1` | `G = 2` | |
|---|---|---|---|
| qwen35 T = 1 | 12.0 | 10.1 | −15 % |
| qwen35 T = 32 | 153.0 | 110.2 | **−28 %** |
| qwen35 T = 128 | 243.4 | 173.8 | **−29 %** |
| qwen35 T = 2048 | 251.7 | 180.7 | **−28 %** |
| qwen35 T = 8192 | 620.8 | 445.2 | **−28 %** |
| glm47 T = 2048 | 176.8 | 132.8 | **−25 %** |
| glm47 T = 8192 | 490.2 | 373.6 | **−24 %** |

`ISOEXEC_MOE_SM100_FC2GROUPS=1|2` pins it. `G = 4` at `BN = 64` is **not** built, and the round-three
review gives the arithmetic for why it would lose rather than win: write one warp's epilogue chunk
cost as `fixed + per_accumulator`, and the two measured points (`E8` ≈ 1250 cycles a chunk, `E4` ≈
750) give fixed ≈ 250 and per-accumulator ≈ 125, so the whole epilogue per item is
`4 · G · (250 + 125 · 8/G) = 1000·G + 4000` cycles — 5000 at `G = 1`, 6000 at `G = 2`, **8000 at
`G = 4`**. More groups add fixed drain cost to a chain that is already the critical path, and a
second generation does not parallelise one sequential chain. What does parallelise it is more warps
on it:

**Sixteen epilogue warps, where a group's mainloop is too short to hide the chain.** Eight warps put
two on each TMEM datapath quarter with four chunk iterations each; sixteen put four with two each.
It is the same step that took four warps to eight and bought 19 %, and both round-three reviews
ranked it first independently. **It is not free, which is why it is a rule and not a constant:**

| row | FC2, 8 warps | FC2, 16 warps | |
|---|---|---|---|
| qwen35 T = 32 | 110.0 | 96.9 | **−12 %** |
| qwen35 T = 128 | 175.1 | 152.7 | **−13 %** |
| qwen35 T = 2048 | 180.8 | 170.3 | **−6 %** |
| qwen35 T = 8192 | 446.5 | 456.1 | +2 % |
| glm47 T = 128 | 51.3 | 51.8 | +1 % |
| glm47 T = 2048 | 132.9 | 142.9 | **+8 %** |
| glm47 T = 8192 | 374.8 | 404.6 | **+8 %** |

Two terms decide it and **both are host-computable, so the rule needs no device read** — the same
property FC1's narrow-tile rule has. First, how many stages a group's mainloop has: at `G = 2` a
group is `L/2 · seg_atoms` K atoms, which at Qwen's `seg_atoms = 1` (a K segment that is exactly one
128-byte TMA atom, i.e. `I = 512` at eight leaves) is four stages — far too few to hide one warp's
chain — while GLM's `seg_atoms = 3` gives twelve, where the chain is already hidden and the extra
warps only add issue contention on the quarter's SMSP. Second, how many TMEM quarters are live: once
an expert averages more than a full 128-row tile, all four warps of a quarter have real rows to
write and contend for one issue port, which is Qwen's own 8192-token row. The rule is therefore
`seg_atoms == 1 && rows ≤ 128 · experts`, and `ISOEXEC_MOE_SM100_FC2WARPS=8|16` pins either so the
`groups` phase can prove the two agree bitwise at one geometry. At 640 threads the register budget
is 102 a thread; FC2 at `G = 2` uses 64 (the carried subtree root halves with the chunk count), so
it is comfortable, and FC1 keeps eight warps and 384 threads unchanged.

* **Warp roles.** Warp 0 is the TMA producer (one elected lane issuing `cp.async.bulk.tensor`),
  warp 1 the single-thread UMMA issuer, warp 2 the TMEM allocator, warps 4–11 the epilogue. An
  epilogue warp's TMEM datapath quarter is its warp index modulo four, so warps 4–7 and 8–11 each
  cover the 128 rows of an accumulator and lane `l` of quarter `q` owns row `32q + l` — which is why
  the epilogue starts at warp 4 and not warp 2. The two groups of four take alternate column chunks
  (`for c = sub·kChunk; c < BN; c += 2·kChunk`), so they read disjoint TMEM columns and write
  disjoint output columns, and `acc_empty`'s arrival count is 256.
* **Every FC2 segment of a group owns its own TMEM accumulator for the whole tile.** Thin experts
  make the per-tile K short (Qwen's FC2 has K = 512, so a segment is one 64-element TMA atom),
  which is exactly the case dtir.md §5 says flips the register rule: the segment tree is evaluated
  straight out of tensor memory, one `tcgen05.ld` per leaf per 8-column chunk, 32 live fp32 at a
  time, with no global leaf tensor, no workspace, no second launch and no atomics. Eight segments
  at `BN = 64` would be 512 TMEM columns — the whole of tensor memory, hence no second generation —
  which is why `L = 8` runs **two groups of four**, four live accumulators against two generations
  of 256 columns each; `L ≤ 4` fits in one group and gets the wider tile instead.
* **FC1 keeps gate and up in two accumulators** and one A tile feeds both, so the GLU epilogue
  never round-trips the projection through memory and the up weights are a second TMA into the
  same stage.
* **Splitting the intermediate width across CTAs is the parallelism that costs nothing.** A
  column block owns its whole K chain, so no work is duplicated and no merge appears. At decode
  a 128-wide FC1 tile leaves the machine idle (Qwen at T = 1 is 8 routed rows over 8 experts, so
  `I/128 = 4` column blocks per expert), and the narrow 32-wide tile turns that into 16. But it is
  not free: a `tcgen05.mma` costs a flat ~17 SM cycles whatever its N, so `N = 32` spends half of
  every instruction on issue overhead and quadruples the instruction count. **The rule is therefore
  about work items, not about rows:** take the narrow tile only when the wide one would not already
  fill the machine, `tile_bound(rows, E) · ceil(I/128) < 2 · SM count`, where `tile_bound` is the
  same host-computable bound `ops.py::_tile_bound` uses so the rule needs no device read. The old
  rule, `rows ≤ 8·E`, took the narrow tile at Qwen T = 32 and T = 128 where the wide tile already
  gives about a thousand items over 148 SMs; correcting it is most of FC1's 241 → 161 µs at T = 128.
  `ISOEXEC_MOE_SM100_FC1TILE=narrow|wide` pins the width and the battery proves the two are
  bit-identical at every served geometry, so the width is a scheduling knob.
* **Persistent grouped scheduler.** A fixed grid of one CTA per SM walks work items
  `item = tile * n_blocks + column_block`, so one wave covers few row blocks and all of their
  column blocks: an expert's weight block is read by the whole wave and stays L2 resident across
  the row blocks that read it. `ISOEXEC_MOE_SM100_GRID` overrides the grid width and the battery
  uses it to prove the output does not depend on how many workers ran.
* **Pipelines.** `STAGES` operand buffers behind an mbarrier pair (`full` taking the TMA's single
  arrival with `arrive_and_expect_tx`, `empty` taking the UMMA's `tcgen05.commit` arrival), and
  the accumulator handoff is one UMMA arrival against one 128-thread release.
* **`tcgen05.alloc` is `.sync.aligned`**: one fully active warp, never one lane. Its only result
  is an asynchronous shared-memory write of the base address, so warp 2 writes a sentinel first
  and every reader spins on it — the first `tcgen05.mma` provably follows a *completed*
  allocation rather than a retired instruction.
* **Padding is explicit, and the fetch height follows the tile.** A row block is one expert's rows.
  Rows past the expert's end are computed and discarded, never stored, so the pad never reaches an
  output and never participates in a reduction — and because a UMMA row's arithmetic reads only
  that row, those rows need not even hold defined data. That is what licenses the **A-fetch
  height**: four TMA box heights (8, 32, 64, 128 rows) and the smallest that covers `end - first`,
  chosen per tile. (The 64-row rung is new this round and **measured neutral** — Qwen's 2048-token
  prefill puts exactly 64 routed rows in an expert, so the old three-rung ladder rounded that to the
  128-row box and zero-filled half of every A stage, and removing that fill moved neither FC1
  (188.4 → 188.1 µs) nor FC2. It is the third independent confirmation that the OOB fill rides in
  TMA request slack the DRAM share was not using; it stays in because it is free and correct.) A TMA box taller than the tensor zero-fills the missing rows *into shared
  memory* and those writes are counted in the mbarrier's transaction expectation, so a four-row
  expert under a 128-row box paid 16 KB per stage for 128 bytes of operand. The battery checks both
  that nothing outside the routed rows is written and that the height does not move a bit.

### Router and dispatch (`csrc/route.cu`)

* **`route_score`** keeps one running fp32 accumulator per (token, expert) and walks the hidden
  axis in ascending order, so the chain is the program and the tile is not. **Six shapes walk that
  same chain, and which one runs is selected on `T·E` — the number of outputs, and therefore of
  chains — from a measured sweep, not from arithmetic:**

  | outputs `T·E` | shape | block tile | threads | per-thread outputs | static smem |
  |---|---|---|---|---|---|
  | < 45 000 | one thread per (token, expert), 4 tokens × 8 experts a warp | — | 32 | 1 | — |
  | 45 000 – 100 000 | **`t22`** | 16 × 32 | 128 | 2 × 2 | 13.8 KB |
  | 100 000 – 200 000 | **`t42`** | 32 × 32 | 128 | 4 × 2 | 18.4 KB |
  | 200 000 – 700 000 | **`tile32`** | 32 × 32 | 64 | 4 × 4 | 19.5 KB |
  | ≥ 700 000 | **`t84w`** | 128 × 32 | 128 | 8 × 4 | 47.1 KB |

  (`tile`, the previous round's 64 × 32 tile of 128 threads at 4×4 and one staging register set, is
  built and pinnable but is no longer selected anywhere; it stays as the control the battery and the
  sweep both compare against.)

  **THE LADDER IS THE FINDING, and it is a two-sided trade with one number on each side.** Every
  tile stages fp32 and reads `float4`, so one four-element `h` group costs `4·(TM+TN)` SM cycles of
  the 128 B/clk shared pipe against `TM·TN` cycles of FFMA (four FFMA warp-instructions issue per
  clock; a warp's LDS.128 moves 512 bytes). The FFMA share of the machine a shape can reach is
  therefore `TM·TN / (4·(TM+TN))` while it is LSU-bound:

  | `TM × TN` | LDS.128 per 4·`h` | FFMA per 4·`h` | pipe | ceiling |
  |---|---|---|---|---|
  | 2 × 2 | 4 | 16 | 4x LSU-bound | 25 % |
  | 4 × 2 | 6 | 32 | 3x LSU-bound | 33 % |
  | 4 × 4 | 8 | 64 | **2x LSU-bound** | 50 % |
  | 8 × 4 | 12 | 128 | 1.5x LSU-bound | 67 % |
  | 8 × 8 | 16 | 256 | balanced (issue: 272 inst / 256 FFMA) | 94 % |

  and the other side is that the warps available are **`outputs/(32·TM·TN)`, fixed by the geometry
  and not by the block shape**. A wider register tile buys pipe headroom and sells latency cover, so
  which side binds is a property of the row: 8×4 at Qwen's 8192-token prefill is 2048 warps
  (13.8 per SM), 8×4 at GLM's 2048-token row would be 128 warps over 148 SMs, which is nothing. That
  is the whole reason the table above is a ladder and the reason the previous round's single 4×4
  choice left 34 µs on the table at the large row and 13 µs at GLM's 2048-token one.

  `sweep_score_sm100.py` is the sweep that placed the four thresholds (both models × every shape,
  one child process per shape because the override is read once per process, a fixed reference GEMM
  timed as a witness at every point so the children's cache states can be shown to agree —
  worst-point witness spread **1.7 %** on the second sweep and 2.6 % on the first, so anything
  under ~3 % is a tie). Microseconds, median of six to ten nonreplaying CUPTI samples:

  | outputs | thread | `t22` | `t42` | `tile32` | `tile` | `t84w` | winner |
  |---|---|---|---|---|---|---|---|
  | 8 192 | **14.4** | 36.5 | 42.2 | 55.1 | 75.1 | 91.9 | thread |
  | 32 768 | **36.4** | 36.6 | 42.3 | 55.2 | 75.8 | 91.9 | thread (tied with `t22`) |
  | 65 536 | 81.4 | **36.8** | 42.5 | 55.5 | 75.8 | 91.9 | `t22` |
  | 131 072 | 155.6 | 47.0 | **42.9** | 55.9 | 75.8 | 92.0 | `t42` |
  | 262 144 | 287.7 | 70.4 | 63.8 | **59.7** | 76.5 | 92.4 | `tile32` |
  | 524 288 | 553.5 | 119.5 | 96.7 | **88.3** | 106.2 | 94.4 | `tile32` (`t84w` within 7 %) |
  | 1 048 576 | 1076.0 | 235.0 | 170.3 | 232.2 | 161.5 | **144.5** | `t84w` |
  | 2 097 152 | 2131.6 | 465.2 | 341.7 | 351.8 | 312.2 | **257.2** | `t84w` |

  (Both sweeps were driven by a script of exactly `sweep_score_sm100.py`'s shape — one child process
  per shape, the same geometries in the same order in every child, the same fixed reference GEMM as
  the witness at every point — because the shape list had to change between them;
  `sweep_score_sm100.py` in the tree now names the six shipped shapes and reproduces the six columns
  below. The 8×8 and `SETS = 3` numbers in "Rejected variants" were taken on builds whose shapes are
  no longer in the source, which is how this package records a rejected variant.)

  (The table is assembled from **two** witnessed sweeps in separate leases — the first over all nine
  shapes that were built, the second over the seven that survived to a second look, including the
  `SETS = 3` pair. The three shapes present in both agree to within 3 % at every point, which is the
  witness spread. Where both a Qwen and a GLM geometry give the same output count the Qwen one is
  shown, and where they differ materially both are quoted in the text.)

  Two points are worth naming. **32768 outputs is a genuine tie** between the thread shape and
  `t22` (36.4 against 36.6), which is Qwen's own `T = 128` row, and neither is within 18x of that
  row's 2.0 µs FFMA floor — see "Remaining gaps". And **524288 outputs is the one size where two
  shapes are inside the witness spread of each other** (`tile32` 88.3 against `t84w` 94.4 at
  Qwen T = 2048, and 100.0 against 94.5 at GLM T = 8192, i.e. each wins one), which matters because
  it is where *both* of the other two served prefill rows land. The threshold is set at 700 000 —
  `tile32` for both — because the sum of the two rows is 3.7 µs better that way and because the row
  it favours, Qwen T = 2048, is the one closer to the baseline.

  `ISOEXEC_MOE_SM100_SCORE=thread|tile32|tile|t84w|t42|t22` pins a shape so the battery can prove all
  six agree **bitwise at one geometry** rather than each being gated only where the heuristic happens
  to choose it. The `T ≥ 256` rule the first version used was E-blind: at GLM's `E = 64` it put a
  tile on rows the thread shape still wins by 2x.

  **What the first tile got wrong, since it was 20x off the baseline's router and is the single
  biggest thing round two fixed.** It was a 128×128 tile of 256 threads at 8×8 outputs each, and it
  measured a flat ~600 µs per block against a ~138 µs per-block FFMA floor — ~23 % of the SM's own
  FMA rate before any starvation. Three terms, all of them scheduling:
  * it staged operands as 16-bit and read them one `LDS.32` at a time, 16 shared reads per 64 FFMAs,
    which exactly saturates the 128 B/clk shared pipe: the *instruction count* was the tax. Staging
    in **fp32** and reading `float4` (LDS.128) makes it 8 reads per 64 FFMAs and takes the per-FMA
    `upcast` out of the inner loop entirely.
  * per thread per chunk it issued 32 predicated 16-bit global loads and then 32 shared stores, in
    two sequential loops between two `__syncthreads`, so at most four loads were ever in flight and
    none of that latency overlapped any arithmetic. The stage is now **double-buffered**: chunk
    *k+1*'s loads are issued into registers *before* chunk *k*'s compute and stored after it, one
    barrier per chunk, 16 bytes per load (`uint4`, eight 16-bit elements) so a row's whole 32-element
    chunk is four loads instead of thirty-two.
  * a 128-wide expert tile zero-padded half of every block at GLM's `E = 64`. 32 divides both
    served `E`.

  The pad is **4 floats, not 1**: at `CH + 4 = 36` floats a staged row is 144 bytes, so eight
  consecutive rows start in eight distinct 16-byte bank groups and a warp's LDS.128 over consecutive
  rows is one wavefront. (The +1 pad was never the 2-way conflict the first version assumed — lanes
  16–31 re-read lanes 0–15's addresses and the shared pipe broadcasts that in one wavefront. The pad
  was not the problem; the instruction width was.)

  **The staged operand pipeline is two register sets deep, and three measured null.** The shared
  stage is double buffered and the global loads are staged through registers, so the prefetch
  *distance* is set by how many chunks of loads are outstanding and not by how many shared buffers
  there are. With one register set a chunk's loads are issued at the top of an iteration and waited
  on at the bottom of the *same* one, so the cover is a single `compute` — ~576 cycles on a 4×4 tile
  against a cold global latency plausibly over 1000, which is exactly the signature both of round
  two's tiles showed (flat 58 µs and 77 µs from `T·E` = 256 to 262144). Two **named** register sets
  put chunk *k+2*'s loads in flight before chunk *k*'s arithmetic and wait for them a whole iteration
  later, so the cover doubles; the sets are indexed by a literal at every call site, never by a loop
  variable — **not even by an unrolled one**, because a `#pragma unroll` loop over the set index in
  the prologue cost the shipped shapes a 16-to-24-byte spill and was rewritten as two `if constexpr`
  lines. Measured on the `route` stage one round ago, across builds (so read ~2 % as noise): Qwen
  T = 2048 113.1 → 108.2, GLM T = 2048 85.9 → 76.0, GLM T = 8192 119.2 → 110.4.

  `SETS` now admits three, and **three is null or worse at every shape and every size** — see
  "Rejected variants". The arithmetic for why: one chunk of a 4×4 tile at `CH = 32` is 8 groups of
  72 instructions ≈ 576 cycles and one chunk of an 8×4 tile is 8 × 140 ≈ 1120, so two sets already
  cover 1150 and 2240 cycles of global latency against the ~600–1000 a warm L2 hit costs. The third
  set buys cover that is not needed and costs 16 to 32 registers, which is the whole of the
  measurement. Every shipped shape therefore takes two, and the SETS = 1 path stays only because
  `tile` is the control.

  **The decode shape's whole schedule is what is in flight.** A thread owns one chain, so its
  arithmetic is `H` dependent FFMAs and cannot be widened; what can be widened is how many of its
  operand bytes are outstanding. `#pragma unroll 8` alone leaves 256 bytes in flight and the thread
  pays one memory latency per 64 hidden elements — ~19k cycles for `H = 2048`, which is the ~20 µs
  it measured. Double-buffering the unrolled block's loads (two *named* register sets, because a
  runtime buffer index is a dynamic array index and puts the whole thing in local memory) doubles
  that to 512 bytes and halves the time: Qwen T = 1 went 44 → 20 → **12 µs**. `blockDim` is 32, not
  256: it changes no arithmetic and no warp count — the work *is* `T·E/32` warps however they are
  packed — it changes granularity, and at Qwen's decode row 256 outputs is one 256-thread block on
  one SM against eight 32-thread blocks on eight.

  The multiply-accumulate is a **declared `__fmaf_rn`**. For 16-bit operands that is bitwise a
  separate multiply and add: the product of two bf16 or fp16 values has at most 22 significand
  bits, so it is exact in fp32 and the second rounding has nothing to lose. (The two forms could
  diverge only if a product underflowed below the fp32 subnormal range while the accumulator was
  itself subnormal, which needs both operands below about 1e-19.) Separating them would double
  the instruction count of a stage that is already CUDA-core bound at prefill — 8192 tokens ×
  256 experts × 2048 channels is 4.3 G multiply-accumulates — for no bits.
* **`route_mechanics`** is one warp per token: `K` exact argmax rounds with a warp reduction on
  the total order `(key, expert id)`, then the selected-set softmax on one lane. A persistent
  grid (8 tokens per CTA, strided) covers decode and prefill with the same program.

  **The lane's keys live in registers across the K rounds, and that is this round's change here.**
  The scan was `for (e = lane; e < E; e += 32)` with a RUNTIME trip count, so its loads issued
  roughly serially and every one of the `K` rounds re-read the whole logits row from L2: 33 µs at
  Qwen's 8192-token prefill for 8.4 MB of logits, ~27x the byte floor, which the round-three review
  read correctly as ~2900 cycles a round against the ~250 a five-level shuffle tree costs. A lane
  now loads its `E/32` keys ONCE, as that many independent coalesced loads, and the rounds become
  register compares plus the same shuffles — and for the sigmoid program the per-key `expf` leaves
  the round as well. Measured: **Qwen T = 8192 32.99 → 14.14 µs**, T = 2048 12.42 → 5.89,
  T = 128 9.73 → 4.7, T = 1 9.54 → 4.8; GLM T = 8192 11.23 → 8.0, T = 2048 5.63 → 4.1.
  **Not one comparison moves**: the scan still visits `e = lane, lane+32, ...` ascending, still
  applies `key > bv || (key == bv && e < bi)`, still maps NaN to `-inf`, and still excludes a
  selected expert by the integer bit test — `m = e >> 5` *is* the register slot when
  `e = lane + 32·m`, which is why the mask indexes the array directly. `EPL` is a template
  parameter with the two served values (8 for `E = 256`, 2 for `E = 64`) and 0 for the loop, so a
  geometry that is not a whole `E/32` — which the battery's `E = 33` and `E = 8` cases are — runs
  the code as it was, and the two paths are gated against the same dense reference.
* **The plan** never reads a value on the host. At prefill it is three launches: a per-block
  integer histogram, one block that turns counts into expert offsets, per-(block, expert) bases
  and the `(expert, first, end)` tile plan with three exclusive scans, and an emit pass. At
  decode — a route count of at most 1024, which covers both models up to T = 128 — it is **one**
  launch: histogram, prefix, ranks, both maps, the canonical combine slots and the tile plan all
  in one CTA and in shared memory, because five launch floors on a stage whose real work is a few
  thousand integer adds is the whole of that stage's cost. The two paths write the same integers
  and the battery gates both.
* **The rank is counted, never taken from an atomic.** A warp walks its sub-chunk of a block's
  routes in ascending order; each route's rank is its expert's running cursor plus `__popc` of the
  lower lanes holding the same expert (`__match_any_sync`). That is warp aggregation used for
  *counting* — the thing dtir.md §5 permits — as against an atomic's *return* used as a slot,
  which is the thing it forbids. It replaced a correct but quadratic in-block count.
* **Eight sub-chunk warps, and the canonical slot read from shared. This round's dispatch work is
  three serial chains, and none of them was work.** The plan stage was the second-largest term at
  Qwen T = 128 and a third of the stage at prefill, and the measurements say why:
  * `emit_ordered_chunk` walked a whole 1024-route block on **ONE warp**: 32 iterations of
    `__match_any_sync` + two `__syncwarp` + `canonical_slot`, and the stage measured **flat at
    ~19.3 µs from 16 blocks to 64** — a per-block latency chain, not work. It is now **eight warps,
    each owning a 128-route sub-chunk**, seeded by an exclusive prefix over the earlier sub-chunks
    of one shared `NW × E` histogram. The ranks are the same integers because a rank is a count over
    the flat route index and the split is by ascending flat index; the cursor now carries the
    expert base too, so the hot loop reads one shared word per route instead of two. Below 128
    routes a sub-chunk the structure switches off (`nw = 1`), because at Qwen's single-token row
    eight histograms over 256 experts would be 2048 shared words zeroed and scanned for four
    iterations of real work — which is exactly what the first build of it cost, and the fix was
    measured as its own build A/B: `small_plan` 5.06 → 4.32 µs at Qwen T = 1 and 4.93 → 4.22 at
    GLM T = 1, with `bases` 7.26 → 6.21 in the same pair from the sixteen-wide walk.
  * `canonical_slot` read the token's `topk` expert ids from **GLOBAL** memory, `topk` loads per
    route, inside that one warp's walk: ~600 cycles of L2 on the critical path of every iteration.
    `kRouteBlock` is 1024 and every admitted `topk` is a power of two no greater than 32, so 1024 is
    a whole number of tokens and a token's routes can never straddle a block — they are already in
    `sids`. It reads shared now.
  * `bases_kernel`'s per-expert walk over the block histogram **reads and writes the same array**,
    so the compiler could not prove that iteration *b+1*'s load does not alias iteration *b*'s store
    (`__restrict__` says nothing about self-aliasing) and issued one dependent L2 round trip per
    block — 64 of them in one CTA at Qwen T = 8192. Sixteen counts are staged in registers first.

  Measured across builds and across leases, so read ~2 % as noise — which none of these is. Per
  kernel: `emit` **19.42 → 5.9 µs** at Qwen T = 8192 and 19.23 → 5.6 at T = 2048, `bases`
  **10.05 → 6.0**, and the fused single-launch decode plan **19.94 → 7.3 µs at Qwen T = 128** — that
  row's largest non-GEMM stage — 7.49 → 6.1 at T = 32 and 10.59 → 6.3 at GLM T = 128. Stage totals:
  `dispatch` **90.6 → 72.4 µs** at Qwen T = 8192, 42.5 → 27.3 at T = 2048, 23.4 → 10.0 at T = 128,
  33.3 → 20.5 at GLM T = 2048 and 55.2 → 42.1 at GLM T = 8192.
* Empty experts produce no tile.
* **The gather is one warp per row, eight rows a block, grid-strided.** The first version launched
  **one 256-thread block per row** — 65536 blocks at Qwen's 8192-token prefill, each moving one 4 KB
  row with one `uint4` per thread and exiting — and measured 536 MB in 131 µs, 4.1 TB/s for a pure
  copy. That is not a bandwidth number; it is ~0.3 µs of block scheduling times 443 blocks per SM.
  A grid sized to the machine (8 blocks per SM, grid-strided) pays the scheduling once: dispatch at
  Qwen T = 8192 went 131 → 92 µs and at GLM T = 8192 74 → 55. Below `4 · SM count` rows it switches
  back to a block per row, because a lone warp moving 4 KB is eight dependent 16-byte loads per lane
  and with a handful of rows there is nothing resident to hide them. Every row is written by exactly
  one owner either way, so the distribution is scheduling and the battery checks the bytes.
* **`combine`** is a separate elementwise gather-combine: four columns per thread, one fp32
  chain over the k slots in canonical order, one conversion. It never touches an atomic, so
  `k = 2` needs no special case. **Its slot loads are issued four at a time**, which is this
  round's change there: `topk` is a runtime bound, so a one-slot-at-a-time loop made every
  `float4` load wait on the previous add — eight serial memory latencies a thread at `k = 8`, and
  the stage measured ~5.5 TB/s against a ~71 µs roof floor at Qwen's 8192-token row. The chain is
  untouched: the adds still run in strictly ascending canonical slot order, one `__fadd_rn` each,
  and only the loads moved. Measured −10.5 µs at Qwen T = 8192 (102.8 → 92.3), −2.8 at T = 2048,
  −1.5 at T = 128 and −1.7 at T = 32.

  **It is templated on `topk` now**, which is the rest of it and which the previous revision put in
  "Remaining gaps". A runtime bound left a scalar tail, and at GLM's `top_k = 4` the loop never
  entered the four-wide block at all — `j` starts at 1 and `j + 3 < 4` is false — so three of that
  model's four loads were strictly serial. With `KT` a compile-time constant all `KT` `float4` loads
  are in flight before the first add, and the chain is still one `__fadd_rn` per slot in strictly
  ascending canonical order. Measured: **GLM T = 8192 54.82 → 48.1 µs**, T = 2048 14.82 → 12.3,
  T = 128 4.13 → 3.2, T = 32 4.16 → 3.0, T = 1 3.14 → 2.5. Qwen's `k = 8` was already four-wide and
  **did not move** (92.51 → 92.9 µs, i.e. inside the noise), which is the honest reading: at
  that row the stage is at 6.2 TB/s
  for 570 MB against the 6.6 TB/s FC1 demonstrates on the same machine, i.e. **93 % of the practical
  roof**, and there is no instruction-level win left in it.
* **`activation`** is the FC1 epilogue on its own, over an already-rounded `[R, 2I]`
  projection, calling the same `glu_epilogue` the FC1 kernel calls. It exists because the
  epilogue's first act is to round the accumulator to the operand dtype, which makes
  `fc1_glu(x, w, plan, p) == activation(fc1(x, w, plan), p)` a *bitwise* structural proof of
  the epilogue — and because the declared SiLU divide is `__fdividef`, a 2-ulp approximate
  division that torch has no operator for, so a plain-torch transcription can bound the
  epilogue but cannot define it. The battery states both: the bitwise identity against
  `activation`, and how far the torch transcription is from it.

## Measured results

> **The tables in this section are the ten-row bringup measurement at round four's digest `f4ecfb88ecd1db4e` and are kept as history (their receipts are `results-round4.json` and `results-round4-flipped.json`). The current numbers, at digest `faff866c9015e1db`, are in "Round five" above.**

Ten nonreplaying per-kernel device-duration samples per provider per row, candidate and baseline
in **one lease on one GPU UUID in alternating order**, warmup outside the profiled scope, and the
kernel-time sum of the whole routed forward — route, dispatch, FC1, FC2, combine — as the metric of
record. Medians in microseconds, with the spread.

**The durations come from CUPTI in process, not from an `nsys` child.** `nsys profile` re-parents
the process it launches, so the GPU context of the measured python is attributed to a PID whose
parent chain `tools/gpu_lease.py` cannot walk back to its own child; the lease reads it as a
*foreign* process and rejects the run, which on a machine with ten concurrent agents is
indistinguishable from a real neighbour. `torch.profiler` with CUDA activity takes the same
quantity from the same interface `nsys` itself uses, with no child to re-parent, so the lease sees
exactly one owner. (`ops/mm/mm_sm100/benchmark.py` is where this was diagnosed and fixed first; its
`--mode cupti` is the same remedy.) Each provider still gets its own process, because the baseline
lives in its own interpreter, and both run inside one lease.

**Rotation membership, and why the ratio is not biased by it.** A CUPTI number depends on what else
shares the measuring process's rotation: a short rotation leaves the operands L2-resident and the
same kernel then measures faster, by ~15 % on a witness the `norms` package's agent published. Here
**every provider is measured in a rotation of exactly one** — one child process, one `step`, warmup
outside the profiled scope, ten repeats of nothing else — so the two providers of a row have
*identical* rotation membership and the ratio carries no membership bias. Both numbers are
consequently **warm**: each side's operands are L2-resident from its own previous iteration, which
is the regime a served layer is in and is the same regime for both. It also means a number here is
not comparable with one taken inside a longer rotation, and the before/after deltas quoted in this
file are all between runs of this same one-provider shape.

Two comparisons in this file are nonetheless across processes and say so where they appear: the six
`route_score` shapes (which cannot share a process, because `ISOEXEC_MOE_SM100_SCORE` is read
once per process precisely so that no two calls in one process can disagree about the program), and
the before/after deltas across builds. For the first, the shape sweep times a **fixed reference GEMM
as a witness at every point in every child**: the children walk the same geometries in the same
order, and the witness's worst-point spread across them is **1.7 %** on the sweep that placed the
8×4 threshold and **2.6 %** on the one that placed the three below it, which is what says they
present the same cache state and the shapes are comparable. Every shape is a distinct kernel symbol
in one build, so nothing there compares two binaries either. For the second, the
deltas are across builds *and* across leases, so anything under about 2 % is noise and is reported
as neutral rather than as a win.

**Baseline: FlashInfer's CUTLASS fused MoE, not vLLM's own kernels — and here is why.** The
pinned `vllm-1.0.0.dev20260620+cu130` wheel from the private mirror (sha256 verified against
`isoexec/pinned-wheels/wheels.txt`; the package inside reports `0.22.1rc1.dev436+g6f573f486`,
installed with `--override` against the same pinned torch in its own venv so the bringup
environment's pins stay untouched) **contains no Blackwell MoE kernels at all**:

```
$ cuobjdump --list-elf .../vllm/_moe_C_stable_libtorch.abi3.so | grep -o 'sm_[0-9]*[a-z]*' | sort -u
sm_80
sm_90a
$ cuobjdump --list-elf .../vllm/_C.abi3.so | ...
sm_75  sm_80  sm_90a
```

So `moe_align_block_size`, `silu_and_mul` and `moe_sum` all fail on a B200 with
`cudaErrorNoKernelImageForDevice`, and vLLM's Triton expert kernels cannot be reached through them
— `fused_experts` dies inside `_prepare_expert_assignment`. The Blackwell backend vLLM's modular
MoE actually resolves to is **`FlashInferExperts`**, and FlashInfer 0.6.12 (the version
`tools/bootstrap_env.py` pinned before `02ae38ee`, installed in that same venv) ships and JITs sm100 kernels. The
baseline is therefore `flashinfer.fused_moe.cutlass_fused_moe` — that backend's kernel, not a
stand-in for it. A second reference, `torch.ops.aten._grouped_mm` with torch dispatch and combine,
is reported beside it: it is the shape a CUTLASS or DeepGEMM grouped-GEMM backend has, it needs no
second interpreter, and it is the same call SM90's own backward uses.

The router is the same torch expression on both sides (each side's own fused router would be a
different *program*, not a different implementation), and the stage table reports it separately so
that both halves of the comparison are kernel against kernel: the expert GEMMs and the combine
against FlashInfer's fused expert path, and this package's `route_score` against whatever torch's
fp32 `x @ w.T` resolves to. FlashInfer fuses permute, both GEMMs, the activation and the finalize
into one launch, so its stage column is a single `experts` entry against this package's
`dispatch` + `fc1` + `fc2` + `combine`; the totals are what compare, and the split is there to say
where each side's time goes.

**How it was driven, and why that is what the policy asks for.** Both providers of a row always run
inside **one lease on one GPU UUID**, in alternating order — that is what makes a ratio mean
anything. What is split up is which *rows* share a lease: this machine is shared with nine other
agents and hands out clean windows of one to three minutes, so a driver that needs twenty loses
every attempt (two attempts at the whole battery in one lease were rejected part-way; the per-phase
and per-row split is what got through). A row is kept only from a lease the monitor reported
uncontaminated; `--resume` keeps the rows already measured so a rejected window costs one row, not
all ten. Reproduce with:

```sh
# one row per LEASE and one row per FILE, because a rejected lease (exit 75) must be re-taken and
# two concurrent leases on two GPUs must not write the same JSON. --flip inverts the provider order.
for row in qwen35:1 qwen35:32 qwen35:128 qwen35:2048 qwen35:8192 \
           glm47:1 glm47:32 glm47:128 glm47:2048 glm47:8192; do
  tag=${row/:/-}
  python tools/gpu_lease.py --timeout 900 --report lease-$tag.json -- .venv-sm100/bin/python \
    isoexec/ops/moe/moe_sm100/run_bench_moe_sm100.py --out r-$tag.json --iters 10 --resume \
    --baseline flashinfer --baseline-python /home/akj2/vllm_qwen_debug/.venv/bin/python --rows $row
done   # then again with --flip into f-$tag.json, then merge the rows in ROWS order and render:
.venv-sm100/bin/python isoexec/ops/moe/moe_sm100/render_results.py results.json --into README.md
```

The baseline interpreter for the table above is `/home/akj2/vllm_qwen_debug/.venv` —
**flashinfer 0.6.12** (the version `tools/bootstrap_env.py` pinned before `02ae38ee`) on torch 2.11.0+cu130. Its torch
is not the bringup pin, and that is immaterial to the comparison: `cutlass_fused_moe` JITs its own
sm100 CUTLASS kernels and torch there is the launch wrapper, not the arithmetic. What it *is* material
to is the router, which is the same torch expression on both sides and whose fp32 GEMM torch resolves
to CUTLASS SIMT SGEMM in both interpreters — so the router comparison is kernel against kernel and
`render_results.py` now reports it that way (see "Reading the table"). The baseline's numbers here
reproduce the previous round's to within 5 % on every row, which is what says the interpreter is the
same one.

The receipts are checked in beside the code: `results.json` is the table below and
`results-flipped-order.json` is the order-effect re-measurement.

### What the floors are

A ratio against a baseline says who is faster; it does not say whether either is close to the
machine. These are the first-principles floors for the same rows, so the table below can be read
against them. Expert weights are the whole story at every row that touches most experts: Qwen's
MoE layer is 1.61 GB of bf16 expert weight (gate_up 1.07 + down 0.54) and GLM's is 1.21 GB, and at
~8 TB/s that is 200 µs and 150 µs of DRAM whatever the kernel does.

| model | T | routed rows | rows/expert | expert FLOPs | weights touched | FLOP floor | DRAM floor |
|---|---|---|---|---|---|---|---|
| qwen35 | 1 | 8 | 1 | 0.05 GF | ~50 MB (8 experts) | ~0 | ~6 µs |
| qwen35 | 32 | 256 | ~1 | 1.6 GF | ~1.0–1.3 GB | ~1 µs | ~140 µs |
| qwen35 | 128 | 1024 | 4 | 6.4 GF | 1.61 GB | 3 µs | 200 µs |
| qwen35 | 2048 | 16384 | 64 | 103 GF | 1.61 GB | 47 µs | 200 µs |
| qwen35 | 8192 | 65536 | 256 | 412 GF | 1.61 GB | 187 µs | 200 µs |
| glm47 | 1 | 4 | 1 | 0.04 GF | ~75 MB | ~0 | ~9 µs |
| glm47 | 2048 | 8192 | 128 | 155 GF | 1.21 GB | 70 µs | 150 µs |
| glm47 | 8192 | 32768 | 512 | 619 GF | 1.21 GB | 281 µs | 150 µs |

Three costs sit on top of those floors and two of them are this op's determinism tax:

* the **fp32 FC2 partials** — `R × H` fp32 written and read again, 1.07 GB at Qwen T = 8192 where
  an operand-dtype partial would be 537 MB;
* the **dispatch gather** — `R × H` read and written, 2 × 268 MB at the same row, which a kernel
  that gathers rows inside FC1 does not pay at all;
* the **fp32 router GEMM**, which the contract requires (`ROUTER_DTYPE = "fp32"`): 4.3 G
  multiply-accumulates at Qwen T = 8192 on CUDA cores, about **126 µs at the fp32 FMA peak**
  (148 SMs × 128 FFMA lanes × ~1.8 GHz), and ~32 µs at T = 2048. Both sides pay this one, and both
  are above it: the baseline's CUTLASS SIMT SGEMM alone is **170 µs at T = 8192 and 58 at T = 2048**
  (1.35x and 1.8x the floor) and this package's score kernel is **260 and 95** (2.1x and 3.0x). That
  the baseline is itself 1.35x off the FFMA floor is the reason "router parity" was a reachable target
  at all — and the kernel names say it is a genuine CUDA-core kernel (`simt_sgemm`), not tensor-core
  emulation, so the floor is the same floor for both. Round four reached parity on the *stage*
  (`route` 262 against 270 at Qwen T = 8192, this package's first router win) while the GEMM kernel
  alone is still 1.5x behind the baseline's; the difference is that this package's top-k and softmax
  selection and softmax are one 14 µs kernel against the baseline's ~100 µs of torch top-k and softmax
  (270.5 µs of `route` minus the 170.0 the SGEMM alone takes).

10 samples per provider per row, `leaves=8`, baseline `flashinfer`. Each row's two providers ran inside one lease on the GPU UUID its line names, in the order its line names, and every row came from a lease the occupancy monitor reported uncontaminated.

| model | T | ours (µs) | spread | flashinfer (µs) | spread | ratio | order | GPU UUID |
|---|---|---|---|---|---|---|---|---|
| qwen35 | 1 | 50.1 | 49.3–51.4 | 83.3 | 82.8–83.8 | **0.60x** | ours/flashinfer | `f8a4f1df-8b46-4cbf-3244-a33b90e06aa9` |
| qwen35 | 32 | 243.3 | 242.2–247.9 | 246.8 | 245.1–248.4 | **0.99x** | flashinfer/ours | `feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc` |
| qwen35 | 128 | 367.5 | 366.7–377.5 | 348.4 | 343.6–355.2 | **1.05x** | ours/flashinfer | `51c31609-c1ae-1fa6-14b9-da2a172ffd67` |
| qwen35 | 2048 | 508.7 | 506.0–521.0 | 505.2 | 501.3–509.8 | **1.01x** | flashinfer/ours | `087b0f09-0d22-7908-e4cb-bb49fd81a455` |
| qwen35 | 8192 | 1153.1 | 1150.9–1180.9 | 1200.4 | 1193.6–1218.6 | **0.96x** | ours/flashinfer | `087b0f09-0d22-7908-e4cb-bb49fd81a455` |
| glm47 | 1 | 52.3 | 52.0–53.7 | 89.5 | 88.9–90.2 | **0.58x** | flashinfer/ours | `feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc` |
| glm47 | 32 | 161.7 | 160.4–165.2 | 211.8 | 209.8–215.6 | **0.76x** | ours/flashinfer | `087b0f09-0d22-7908-e4cb-bb49fd81a455` |
| glm47 | 128 | 168.8 | 167.0–173.0 | 220.3 | 219.0–221.2 | **0.77x** | flashinfer/ours | `feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc` |
| glm47 | 2048 | 381.2 | 380.3–391.7 | 442.6 | 440.0–448.6 | **0.86x** | ours/flashinfer | `087b0f09-0d22-7908-e4cb-bb49fd81a455` |
| glm47 | 8192 | 897.1 | 895.4–913.4 | 1038.8 | 1031.6–1049.2 | **0.86x** | flashinfer/ours | `feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc` |

Per-stage medians, microseconds of kernel time per routed forward. FlashInfer fuses permute, both GEMMs, the activation and the finalize into one launch, so its whole expert path is the single `experts` column against this package's `dispatch` + `fc1` + `fc2` + `combine`. The baseline's split is recomputed here from its per-kernel medians, so `route` is its fp32 router GEMM plus its top-k and softmax -- the same three things ours' `route` is.

| model | T | provider | route | dispatch | fc1 | fc2 | experts | combine | other | total | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35 | 1 | ours | 19.2 | 7.0 | 11.4 | 9.6 | — | 2.7 | — | 50.1 | 7 |
| qwen35 | 1 | flashinfer | 12.0 | 7.0 | — | — | 63.9 | — | — | 83.3 | 15 |
| qwen35 | 32 | flashinfer | 26.2 | 7.7 | — | — | 214.0 | — | — | 246.8 | 15 |
| qwen35 | 32 | ours | 27.3 | 8.8 | 107.2 | 96.4 | — | 3.5 | — | 243.3 | 7 |
| qwen35 | 128 | ours | 41.2 | 10.0 | 160.6 | 151.5 | — | 4.2 | — | 367.5 | 7 |
| qwen35 | 128 | flashinfer | 27.1 | 8.0 | — | — | 313.0 | — | — | 348.4 | 15 |
| qwen35 | 2048 | flashinfer | 88.8 | 5.7 | — | — | 415.3 | — | — | 505.2 | 16 |
| qwen35 | 2048 | ours | 99.3 | 27.3 | 188.7 | 167.7 | — | 25.8 | — | 508.7 | 10 |
| qwen35 | 8192 | ours | 261.9 | 72.4 | 281.1 | 445.5 | — | 92.8 | — | 1153.1 | 10 |
| qwen35 | 8192 | flashinfer | 271.5 | 9.6 | — | — | 937.5 | — | — | 1200.4 | 16 |
| glm47 | 1 | flashinfer | 10.7 | 10.1 | — | — | 69.1 | — | — | 89.5 | 21 |
| glm47 | 1 | ours | 14.5 | 7.0 | 18.6 | 9.8 | — | 2.4 | — | 52.3 | 7 |
| glm47 | 32 | ours | 26.0 | 7.6 | 76.1 | 49.2 | — | 2.9 | — | 161.7 | 7 |
| glm47 | 32 | flashinfer | 27.2 | 7.4 | — | — | 177.0 | — | — | 211.8 | 21 |
| glm47 | 128 | flashinfer | 26.0 | 8.2 | — | — | 185.4 | — | — | 220.3 | 21 |
| glm47 | 128 | ours | 27.1 | 9.5 | 77.5 | 51.4 | — | 3.1 | — | 168.8 | 7 |
| glm47 | 2048 | ours | 60.8 | 20.5 | 155.2 | 132.9 | — | 12.4 | — | 381.2 | 10 |
| glm47 | 2048 | flashinfer | 49.1 | 5.6 | — | — | 389.8 | — | — | 442.6 | 22 |
| glm47 | 8192 | flashinfer | 90.3 | 9.7 | — | — | 949.2 | — | — | 1038.8 | 22 |
| glm47 | 8192 | ours | 105.0 | 42.1 | 331.1 | 370.5 | — | 48.1 | — | 897.1 | 10 |


### Reading the table

**The expert MLP now beats the baseline at every one of the ten rows.** `fc1 + fc2` against
FlashInfer's whole fused expert path — unchanged this round, and reported again because it is what
says the residual is no longer the expert GEMMs:

| row | ours fc1+fc2 | flashinfer experts | ratio | round three |
|---|---|---|---|---|
| qwen35 T=1 | 21 | 64 | **0.33x** | 0.33x |
| qwen35 T=32 | 204 | 214 | **0.95x** | 0.96x |
| qwen35 T=128 | 312 | 313 | **1.00x** | 1.01x |
| qwen35 T=2048 | 356 | 415 | **0.86x** | 0.86x |
| qwen35 T=8192 | 727 | 938 | **0.78x** | 0.78x |
| glm47 T=1 | 28 | 69 | **0.41x** | 0.40x |
| glm47 T=32 | 125 | 177 | **0.71x** | 0.68x |
| glm47 T=128 | 129 | 185 | **0.70x** | 0.70x |
| glm47 T=2048 | 288 | 390 | **0.74x** | 0.73x |
| glm47 T=8192 | 702 | 949 | **0.74x** | 0.74x |

and the router, which both sides compute from the same torch expression on the baseline's side and
from this package's own kernels on ours, so this is kernel against kernel:

| row | ours route | flashinfer route | ratio | round three | what the baseline runs |
|---|---|---|---|---|---|
| qwen35 T=1 | 19.2 | 12.0 | 1.60x | 1.73x | cuBLAS `internal::gemvx::kernel` + torch top-k/softmax |
| qwen35 T=32 | 27.3 | 26.2 | **1.04x** | 1.23x | `cutlass_80_simt_sgemm_128x32_8x5_tn` |
| qwen35 T=128 | 41.2 | 27.1 | 1.52x | 1.68x | `cutlass_80_simt_sgemm_128x32_8x5_tn` |
| qwen35 T=2048 | 99.3 | 88.8 | 1.12x | 1.23x | `cutlass3x_sm100_simt_sgemm_..._64x32x16_..._3_tnn` |
| qwen35 T=8192 | 261.9 | 271.5 | **0.96x** | 1.15x | `cutlass3x_sm100_simt_sgemm_..._128x128x16_..._3_tnn` |
| glm47 T=1 | 14.5 | 10.7 | 1.36x | — | cuBLAS `gemvx` + torch top-k/sigmoid |
| glm47 T=32 | 26.0 | 27.2 | **0.95x** | 1.02x | `cutlass_80_simt_sgemm_...` |
| glm47 T=128 | 27.1 | 26.0 | **1.04x** | 1.09x | `cutlass_80_simt_sgemm_...` |
| glm47 T=2048 | 60.8 | 49.1 | 1.24x | 1.55x | `cutlass_80_simt_sgemm_64x128_8x5_tn` |
| glm47 T=8192 | 105.0 | 90.3 | 1.16x | 1.22x | `cutlass3x_sm100_simt_sgemm_..._64x32x16_..._3_tnn` |

**The router is 0.95x–1.60x of the baseline's, from 1.02x–1.73x, and it is ahead at two rows —
including Qwen's largest** (0.96x at T = 8192 and 0.95x at GLM T = 32), which is the first time this
package's router has beaten the baseline's at any geometry. It is within 5 % at two more
(GLM T = 128 at 1.04x and Qwen T = 32 at 1.04x), and the two rows still well behind are both at
32768 outputs or below, where the arithmetic is 2 µs and everything is latency. Split into the two
kernels, against the FFMA floor `2·T·E·H` at 148 SMs × 128 lanes ×
2 FLOP × 1.8 GHz. (These are per-**kernel** medians out of the same JSON; the `route` column of the
stage table above is measured in its own staged rotation and is within 5 % of their sum at every
prefill row and at the decode rows differs by up to 20 % in either direction, because at T = 1 the
kernels are 15–20 µs of launch-bound work whose attribution depends on the rotation. Where the two
disagree the stage number is the one the totals are built from and the kernel numbers are the ones a
before/after delta is taken on.)

| row | `score_` | `mechanics` | FFMA floor | ours score / floor | baseline SGEMM | baseline / floor |
|---|---|---|---|---|---|---|
| qwen35 T=128 | 37.3 | 4.7 | 2.0 | 18.7x | 17.6 | 8.8x |
| qwen35 T=2048 | 97.2 | 5.9 | 31.5 | **3.1x** | 58.6 | 1.9x |
| qwen35 T=8192 | 259.8 | 14.1 | 126.0 | **2.1x** | 170.2 | 1.35x |
| glm47 T=2048 | 56.5 | 4.1 | 7.9 | 7.2x | 37.2 | 4.7x |
| glm47 T=8192 | 100.4 | 8.0 | 31.5 | **3.2x** | 61.4 | 1.9x |

That is the honest statement of where the router stands: at Qwen's largest row it is at **48 % of the
CUDA-core FFMA floor against the baseline's 74 %**, and the gap is structural — the 8×4 tile's own
LSU bound at that row is 189 µs (2048 warps × 512 groups × 12 LDS.128 × 4 SM-clk / 148 SMs) and it
measures 260, i.e. **74 % of the bound it was built into** (the round-four review argues the bound is
218 µs rather than 189 once the 3.46-blocks-per-SM wave quantisation is charged, which would make it
84 % — its correction is recorded there and the experiment it implied was built and did not hold).
Only an 8×8 register tile has a bound
below 189, and every 8×8 shape built this round lost: see "Rejected variants" and the round-four
review. The same arithmetic at the 524288-output rows gives `tile32` a 63 µs LSU bound (1024 warps ×
512 groups × 8 LDS.128 × 4 SM-clk / 148 SMs) against a measured 88–100, so **every shipped tile is at
70–75 % of its own structural bound and each one's bound is set by its register tile** — which is why
this round's lever was the tile and not the pipeline, and why the next one has to be the tile again.

**Where the remaining whole-forward loss is.** One row is more than 1 % behind the baseline and it is
5.5 % behind; one other is level with it to 0.7 %. Decomposing the gap (ours minus baseline, µs, per stage):

| row | gap total | from `fc1+fc2` | from `route` | from `dispatch` | from `combine` |
|---|---|---|---|---|---|
| qwen35 T=32 | **−4** | −10 | +1 | +1 | +4 |
| qwen35 T=128 | **+19** | −1 | +14 | +2 | +4 |
| qwen35 T=2048 | **+4** | −59 | +11 | +22 | +26 |
| qwen35 T=8192 | **−47** | −211 | −10 | +63 | +93 |

* **At Qwen prefill the whole remaining gap is the determinism tax, and the router no longer
  contributes to it.** At T = 8192 `fc1 + fc2` is 206 µs *faster* than FlashInfer's fused expert
  path and `route` is 10 µs faster as well; the row is 47 µs ahead overall because `dispatch` (+63)
  and `combine` (+93) are passes the fused kernel does not launch separately. **`dispatch` +
  `combine` is 165 µs, from 183, against a byte floor of 132 µs** (below).
* **Qwen T = 128 is the only row still behind and it is the router.** `fc1 + fc2` is at 0.99x, and
  of the +19 µs gap **+14 is `route`** — 37.3 µs of `score_thread_kernel` against a 2.0 µs FFMA
  floor and an ~18 µs L2 floor, which is the one shape neither the ladder nor `t22` improves (they
  tie at 36.4 against 36.6 in the witnessed sweep). "Remaining gaps" item 1 has it.
* **The byte floor for the transport passes, stated.** At Qwen T = 8192 the gather writes
  `R × H` bf16 = 268 MB and reads the 33.5 MB of `x` (each row eight times, and `x` is L2-resident),
  so ~302 MB crosses DRAM; the combine reads `R × H` fp32 = 537 MB and writes `T × H` bf16 = 33.5 MB,
  so 570 MB. That is **872 MB, which is 132 µs at the 6.6 TB/s FC1 demonstrates on this machine and
  109 µs at a nominal 8 TB/s**. Measured: gather 57.1 (floor 46, **80 %**), combine 92.9 (floor 86,
  **93 %**), plan 15.3 µs of pure latency on top — 165 µs against 132. What is left there is the
  plan's four launches and the gather's 20 %, not the combine.
* **FC2 is still the largest stage at Qwen T = 8192** at 446 of 1153, against `score`'s 260 and
  FC1's 281.

**The measurement order, bounded again — and this round every row was re-measured flipped, not
three.** The runner takes the alternation parity from the row's position in `ROWS` rather than from
its position in the call, so the table above genuinely alternates (five rows each way) even though it
was driven one row per lease, and `--flip` inverts it. All ten rows were then re-measured with the
order inverted, each in its own fresh lease:

| row | ratio, table | ratio, flipped | flipped order | change |
|---|---|---|---|---|
| qwen35 T=1 | 0.601x | 0.564x | flashinfer/ours | **−6.1 %** |
| qwen35 T=32 | 0.986x | 0.984x | ours/flashinfer | −0.1 % |
| qwen35 T=128 | 1.055x | 1.063x | flashinfer/ours | +0.8 % |
| qwen35 T=2048 | 1.007x | 1.008x | ours/flashinfer | +0.1 % |
| qwen35 T=8192 | 0.961x | 0.959x | flashinfer/ours | −0.2 % |
| glm47 T=1 | 0.584x | 0.601x | ours/flashinfer | +2.9 % |
| glm47 T=32 | 0.764x | 0.731x | flashinfer/ours | **−4.3 %** |
| glm47 T=128 | 0.766x | 0.752x | ours/flashinfer | −1.8 % |
| glm47 T=2048 | 0.861x | 0.869x | flashinfer/ours | +0.9 % |
| glm47 T=8192 | 0.864x | 0.848x | ours/flashinfer | −1.8 % |

**Read this as a variance bound, not an order bound, and the split between the two batch regimes is
the point.** At the four prefill rows the change is **+0.1 to −1.8 %** and at T = 128 it is under
1 %, so every prefill conclusion in this file is drawn at a margin larger than the measurement's own
scatter — the one exception being the single comparison this file explicitly calls a tie (`tile32`
against `t84w` at 524288 outputs). At the **decode** rows it is up to 6.1 %, and the two T = 1 rows
move in **opposite** directions (Qwen −6.1 %, GLM +2.9 %), which is what says the term is run-to-run
and device-to-device variation and not the provider order: a 44–52 µs row is seven kernel launches
deep and its total is dominated by how the two providers' launches happen to pack. The honest bound
is therefore **2 % at prefill and 6 % at decode**, and the decode ratios should be read as "0.55–0.62x",
not as three significant figures. `results-flipped-order.json` is that re-measurement. The twenty
runs were spread over **six** of the machine's seven devices, so the per-row UUID is load-bearing and
is recorded; the previous round had nine of ten rows on one device, which made its 0.7 % bound look
tighter than the quantity really is.

### Fable schedule review, round one

At the first measured result a Fable subagent was given this package's sources, the per-stage
`results.json`, the CUPTI kernel lists for both providers, the shape table above and the baseline's
stage split, and asked for a scheduling critique. It had no GPU. What it returned is recorded here in
full shape because most of it is a better account of my own numbers than the one I wrote, and two
items are correctness, not speed. Nothing below is measured by me unless it says so; the estimates
are its arithmetic from my numbers and the ISA, and the discriminating measurements it names are
listed at the end as the next step.

**Two things my table said that I had not read off it.**

1. *The decode router is 40–55 µs over the baseline on every row with T ≤ 128, on both models, and it
   is the cheapest µs in the package.* `score_thread_kernel` is 62 µs flat from T = 32 to T = 128 and
   ~44 µs at T = 1. Per thread it is a 256-iteration loop of two 16-byte loads then 8 dependent
   FFMAs; 62 µs / 256 = 240 ns ≈ 460 cycles an iteration, which is one L2 round trip with nothing
   overlapped, against a ~9 µs per-block bandwidth floor. Fix: `#pragma unroll 8` with the 16 `uint4`
   loads hoisted above the FMAs (~80 registers, still 3 blocks/SM) and `blockDim = 32` so T = 1
   spans 8 SMs instead of 1. Its estimate: T = 1 → ~5 µs, T = 32/128 → ~10–15 µs, which is −43/−52/−47 µs
   on Qwen and −33/−48/−45 on GLM, and takes qwen35/T = 1 from 1.12x to ~0.55x and glm47/T = 1 from
   0.87x to ~0.5x.
2. *The baseline's router GEMM is faster than the fp32 FFMA peak, so my 20x-off-cuBLAS gap is
   probably not a fair floor.* cuBLAS at Qwen T = 8192 is 8.59 GFLOP / 98.9 µs = **86.9 TFLOP/s**, and
   the CUDA-core peak is 148 × 256 FLOP/clk ≈ 72–80 TFLOP/s. No SGEMM runs at 110 % of its FFMA peak.
   The pinned wheel is cu130, and cuBLAS 13 turns on BF16x9 fp32 emulation on the tensor cores for
   fp32 GEMMs on Blackwell unless the caller sets the emulation strategy. If that is what ran then
   (a) it is not "the identical math" — the products are exact but the accumulation grouping is not
   an ascending chain, and (b) 29.5 µs at T = 2048 is not reachable by any legal CUDA-core kernel,
   whose FFMA floor is ~28–30 µs at T = 2048 and ~110–120 µs at T = 8192. **This is a caveat on
   README "Remaining gaps" item 3 as I wrote it**: the honest floor for my chain is the FFMA floor,
   not the measured cuBLAS time, and which one cuBLAS ran is settled for free from the kernel names
   in `results.json` (an `nvjet` name versus an sgemm-family one) or by one ncu pass.

   > **Settled, and the review's conclusion is right for the wrong reason.** The kernel names in
   > `results.json` are `cutlass3x_sm100_simt_sgemm_...` and `cutlass_80_simt_sgemm_...`, with
   > cuBLAS `internal::gemvx::kernel` at T = 1: **SIMT, i.e. CUDA-core FFMA, not BF16x9 emulation.**
   > What was wrong was the *input*: the 98.9 µs it divided into was the baseline's `route` column,
   > and that column had the router SGEMM misclassified out of it (see "Reading the table"). The
   > SGEMM alone is **171.9 µs** at T = 8192, which is 50 TFLOP/s — 65 % of the CUDA-core peak, not
   > 110 % — and 58.6 µs at T = 2048, not 29.5. So the arithmetic that made the review suspect
   > emulation was reading a number that did not mean what it said, and the conclusion it drew
   > anyway ("use the FFMA floor as the bar") is the right one: the FFMA floor is now what
   > "What the floors are" states for both providers.

**The router tile kernel: my occupancy story was wrong and the body is the larger factor.** 98
registers round to 104/thread = 26.6k per block and 33.8 KB of static smem both admit **2 blocks per
SM**, not 1; one block per SM is a *grid* fact (32 blocks at T = 2048, 128 at T = 8192) and the
resource limit never binds. Per block the kernel is ~600 µs at every T — 2048 iterations at ~550
cycles each, against a per-SM FFMA floor of 138 µs, so **the SM runs at ~23 % of its own FMA rate
before any starvation is counted**, and starvation (116 of 148 SMs idle at T = 2048) is a 4.6x
multiplier on top at that row but only 1.16x at T = 8192. Its decomposition: ~220 µs of LDS-pipe and
`unroll 1` exposure (the 16 LDS.32 : 64 FFMA ratio exactly saturates the 128 B/clk shared pipe, so
the *instruction count* is the tax, not the duplication), ~180 µs of **exposed staging latency**
(32 predicated `LDG.U16` then 32 `STS` per thread per chunk, two sequential loops, single-buffered
between two `__syncthreads`, ≤ 4 loads in flight) — a term I had not listed at all — and 138 µs of
real FMA. It also **corrected my bank-conflict claim**: `ws[b*16+ec][c]` with the +1 pad gives
bank `(r + c) mod 32` over 16 distinct banks for lanes 0–15 while lanes 16–31 read the *same 16
addresses*, which is a broadcast the shared pipe serves in one wavefront, so it is 1 wavefront per
LDS and not the 2-way conflict I had assumed when I put the question to it.

Its replacement design, which is the concrete form of "re-tile the router" in the gaps list: block
tile **64 tokens × 32 experts, 128 threads, 4×4 outputs per thread**, operands staged in **fp32**
(no per-FMA converts) as `xs[64][36]`/`ws[32][36]` — CH = 32 plus a 4-float pad, so 8 consecutive
rows land in 8 distinct 16-byte bank groups — **double-buffered at 27.6 KB**, read with **LDS.128**
so the pipe cost is per unique 128-byte wavefront and the duplicated lanes are free (shared pipe at
50 %, not 100 %), staging loads for chunk k+1 issued before chunk k's compute, ~55 registers and 8
blocks/SM. The chain is untouched: a thread still owns a whole (t, e) chain ascending in h, and
LDS.128 only changes how many h-steps arrive per instruction. Estimate: Qwen T = 2048 ≈ 55–70 µs
(from ~590), T = 8192 ≈ 190–240 (from ~605), GLM T = 2048 ≈ 20–35 (from ~550), T = 8192 ≈ 60–80.
It also notes that at GLM (E = 64, BN = 128) the current tile **zero-pads half of every block**, which
is why GLM's router is as slow as Qwen's, and that the `T >= 256` thread/tile switch is E-blind and
should select on `T·E` (crossover ≈ 50–65k outputs: Qwen T ≈ 200, GLM T ≈ 900).

**Why the A-fetch height bought 13 µs and not ~350.** My fill-volume arithmetic was right about the
bytes and wrong about the rate. `mm_sm100` §4.4's 9 TB/s aggregate was fitted on a decode-shaped
dense GEMM whose only work was TMA delivery from an L2-resident B, where the TMA request stream is
the sole limiter and OOB rows still cost request slots. Here at T = 128 every weight byte is read
once from DRAM, so each CTA is DRAM-share-bound at ~54 GB/s and the TMA engine has request slack to
absorb the OOB rows — and my own pre-fix data refutes a ~32–37 B/clk per-SM fill rate directly, since
FC1 moved 768 KB of TMA bytes per item in ≤ 9 µs, i.e. ≥ 85 GB/s per SM *including* the fill. So the
README's explanation ("the fill never leaves the SM") is the right conclusion from the wrong premise;
the real reason is that the fill rides in request slack that the DRAM share was not using.

**Where the 544 µs on `fc1 + fc2` at qwen35/T = 128 actually goes**, per item (FC1 27.7 items per CTA
→ 8.7 µs each; FC2 55.4 → 5.5 µs each):

| rank | term | cost | why |
| --- | --- | --- | --- |
| 1 | **FC2's serialized epilogue** | ~2.6 of 5.5 µs per item, ~145 of 303 µs | L = 8 × BN = 64 = 512 TMEM columns is one accumulator generation, so the issuer waits `acc_empty` for the *whole* epilogue: 8 chunks of (8 `tcgen05.ld` → one `wait::ld` drain → 8 `leaf_tree<8>` → two float4 stores). **The epilogue is ~3x the mainloop.** |
| 2 | FC1's narrow-tile UMMA overhead + pipeline drain | ~60–100 of 241 µs | N = 32 spends half of each `tcgen05.mma` in the ~17 flat cycles of issue overhead, and 6 stages hold 1/5 of an item so the pipe drains at every item boundary. **The `rows <= 8E` narrow rule is far too generous**: at T = 128 the wide tile already gives 1024 items (7 waves), so the rule should be `tiles · ceil(I/128) < ~300` — one host line in `experts.cu`. |
| 3 | handoff bubbles | ~40 µs | commit → epilogue wake and 128 arrives → issuer wake, with the producer also stalled because the stages are already full. FC1's TMEM is 64 (narrow) / 256 (wide) columns, so **a second accumulator generation fits** (128 / 512) and the kernel simply never indexes by generation; `gen & 1` on the column offset plus a second `acc_full`/`acc_empty` pair removes this term for FC1 and for FC2 at L ≤ 2. |
| 4 | the fill | 13 µs, already removed | measured |

and the M = 128 padding I priced at ~1000 µs of waste is **~90–160 µs of issued tensor time** (1.31M
UMMAs × ~34 cycles / 148 SMs) that is mostly hidden behind DRAM — **so "Remaining gaps" item 6 as I
wrote it overstates the padding by ~7x**, and the lever at small batch is the epilogue serialization,
not the pad.

**Why 1.5–1.7x at small T and 1.00x at prefill.** Fixed cost per work item against mainloop length:
~3 µs of epilogue + handoff + refill per item is 40–75 % of a 1–5 µs item at T = 128 and 12 % of a
25 µs item at T = 8192. FlashInfer pays the same M = 128 padding (it cannot batch experts either —
my "option 1" is impossible, not merely illegal), but its N per A-fetch is 128–256 with a
`cta_group::2` pair, so it issues 4–8x fewer UMMAs per weight byte; its accumulator is trivially
double-buffered because it has no tree; and its FC2 epilogue writes bf16 and does no tree at all.
It also flags that both kernels are 2–3x off the FLOP floor at prefill (Qwen T = 8192: 187 µs of
FLOP against 1106 mine and 1107 FlashInfer's), that my FC1 wide item moves 1.5 MB in 25–29 µs =
60 GB/s per SM against ≥ 130 GB/s demonstrated by `mm_sm100`'s dense prefill, and that FC2 at
Qwen prefill has K = 512, so **the whole 128 KB A tile fits shared memory once** and B could be
streamed across the tile's 32 column blocks (TMA bytes per 64-column block 192 KB → 64 KB, A's L2
traffic 32x down). GLM's K = 1536 cannot do that; there the only structural way out is a merge-stack
FC2 (post-order fold of rounded leaves into 3 TMEM nodes via `tcgen05.st`, 4·BN columns → BN = 128 at
L = 8), same tree and same rounding points, ranked last.

**The dispatch gather is not bandwidth-bound.** 131 µs for 536 MB is 4.1 TB/s because
`gather_kernel` launches **one 256-thread block per 4 KB row** — 65536 blocks, one `uint4` per
thread, exit — so it is paying ~0.3 µs of block scheduling × 443 blocks per SM. One warp per row,
8 rows per block, grid-stride: ~7 TB/s, −55 µs at T = 8192. It also rules out the two alternatives I
had listed as open: per-row TMA would issue 8.4M TMA ops at T = 8192 against 648 cycles of UMMA per
stage, and `cp.async.bulk` cannot reproduce the 128-byte swizzle (8 bulk copies per row); the
workable form is Ampere `cp.async` 16 B/thread from a producer warpgroup completing on the same
`full` barrier via `cp.async.mbarrier.arrive.noinc`. And it flags that **TRT-LLM/FlashInfer's
`cutlass_fused_moe` does materialise the permuted activations** in its expand/permute kernel, so the
README's claim that the baseline does not pay this pass is probably wrong — its `experts` column
absorbs it.

**Two correctness items, both zero-cost, and one non-item.**

* *`tcgen05.alloc` plus the sentinel spin is formally unordered* — the same class as `mm_sm100`'s F1.
  The sentinel is a generic-proxy `st.shared` while the allocation result is written by the
  async (tensor-core) proxy to the same word, with no `fence.proxy.async.shared::cta` between them;
  it works because the alloc takes ~0.5 µs. Owed: that fence after the sentinel store, and
  `tcgen05.fence::before_thread_sync` after `allocate()` before the `__syncthreads`, since cute's
  `allocate()` contains no fence.
* *`mechanics_kernel<8,8,1>`'s spill is the `pick[p]` dynamic index*, not register pressure: `for p <
  j` with a runtime `j` forces `pick[]` to local memory because MODE 1's per-round `expf` makes
  ptxas decline to unroll the j-loop. Owed: a per-lane 32-bit mask over the lane's own experts
  (`e = lane + 32m`, bit m), which is an exact integer test with no array and makes K = 16 stop being
  O(K) per element.
* *The TMEM lane field is not a bug here.* Every epilogue warp addresses `tmem_base + col` with lane
  0 rather than `(quarter*32) << 16`; the foundation kernel does the same and is bit-identical to
  cuBLAS, so the hardware derives the quarter from the warp. OR-ing the lane bits in is free
  insurance against a stricter part, nothing more.

It found nothing else wrong: the `acc_full`/`acc_empty` counts and phase parities line up, the fences
are on the right sides, `umma_arrive` elects one lane inside cutlass so the warp-wide call issues one
commit, the stale rows above the fetch height cannot cross into a reduction (row m of `A·Bᵀ` reads
only row m of A, and `row < end` discards the rest), `expect_tx` matches the reduced box,
`emit_ordered_chunk`'s `__syncwarp` orders the cursor reads before the leader's write, and `total`
is read after the plan launch.

**What was changed as a result, at the time: nothing in `csrc`.** Every number in the round-one
"Measured results" and all 162 determinism checks were taken against one kernel digest
(`7469d64a8dfc13b0`); editing the sources then would have retired that proof without re-earning it.
**The next round applied all five of its ranked items plus both correctness items**, re-earned the
whole battery against the new digest, and the table in "Measured results" is the result. Its
projection for 1+2+3+4+5 applied was qwen T = 1 ≈ 0.54x, T = 128 ≈ 1.19x, T = 2048 ≈ 0.95x,
T = 8192 ≈ 0.90x, glm T = 2048 ≈ 0.86x, T = 8192 ≈ 0.89x. **Measured: 0.68x, 1.40x, 1.24x, 1.18x,
1.06x, 1.00x.** It was right about the direction and the ranking on every item and optimistic by
1.1x–1.3x on the magnitude at prefill, because two of its estimates rested on arithmetic that the
measurements corrected — the shared pipe's per-lane cost under LDS.128 (see "Rejected variants") and
the assumption that `BN = 32` would buy FC2 a useful second accumulator generation. Its decode estimate was optimistic for the
same reason in miniature: it expected the unrolled decode router at ~5 µs and it is 12, because a
thread owning one chain is bounded by how many of its operand bytes are in flight and an unroll on
its own only puts 256 there.

**The measurements it asked for, ~5 GPU-minutes, in its order.** All five were taken in the next
round and are reported where they belong: the baseline route kernel's name came free out of
`results.json` (`cutlass3x_sm100_simt_sgemm_...`, so CUDA-core FFMA and not BF16x9 emulation — see
"Reading the table"), the `T·E` sweep is `sweep_score_sm100.py` and set both thresholds in
`score_cuda`, and the ncu pass on FC1 and FC2 replaced the two ablation builds it asked for because
`sm__pipe_tensor_cycles_active` separates mainloop from epilogue directly (12.7 % for FC2, matching
the analytic mainloop to three figures). The original list: the baseline route kernel's name and
`sm__pipe_tensor_cycles_active` from
`run_ncu_moe_sm100.py`'s metric list, which settles what "router parity" even means; an ncu stall
breakdown on `score_tile_kernel` at T = 2048 (`smsp__average_warp_latency_issue_stalled_long_scoreboard`
for the staging term, `short_scoreboard` + `mio_throttle` for the LDS term, `sm__inst_executed_pipe_fma.pct`
overall); two FC2 epilogue-ablation builds at T = 128 (tree replaced by a store of `raw[0]`, then the
loads removed) to separate the tree cost from the drain cost; FC1 wide rebuilt with `STAGES=3` at
T = 8192 to test whether the prefill item is latency-exposed; and a 10-point `T ∈ {64,128,256,512,1024}`
× both models sweep to place the thread/tile threshold on `T·E`.

### Fable schedule review, round two

With the round-one items applied and measured, a second Fable subagent was given the current
sources, the new per-stage table, the ncu counters below, the score-shape sweep and a list of what
had changed, and asked the same question. It had no GPU. **Three of the four cheap items it ranked
were built and measured, and two of them did nothing** — which is recorded here because a
scheduling estimate that fails is evidence about where the time is, not a wasted lease.

**The ncu evidence both reviews were given** (Qwen T = 128, three launches each, `--replay-mode
kernel`; `run_ncu_moe_sm100.py`, whose raw-CSV parser had to be fixed first — the long-format
parser it shipped with silently returned nothing):

| kernel | µs/launch | tensor% | fma% | barrier | long_sb | short_sb | wait | warps% | regs |
|---|---|---|---|---|---|---|---|---|---|
| FC1 `grouped<bf16,1,1,128,4>` | 162 | **42.2** | 1.4 | 49033 | 170936 | 5713 | 6809 | 18.7 | 96 |
| FC2 `grouped<bf16,8,0,64,6>` | 249 | **12.7** | 4.1 | 75462 | 245550 | 20013 | 32312 | 18.8 | 96 |
| `score_thread<bf16>` | 40 | 0 | 10.7 | 0 | 47847 | 863 | 4183 | 10.6 | 156 |
| `mechanics<8,8,0>` | 12.3 | 0 | 5.8 | 0 | 1726 | 2247 | 7864 | 12.2 | 39 |
| `gather<bf16>` | 5.7 | 0 | 1.6 | 0 | 2843 | 299 | 351 | 10.4 | 54 |

(Before the round-one items, FC1's tensor pipe was 26.9 % and FC2's 10.2 %, with barrier stalls of
104376 and 139752. The stall columns are `smsp__average_warp_latency_issue_stalled_*.ratio`; read
them as relative magnitudes.)

> **This table is round two's, and neither round three nor round four could refresh it: Nsight
> Compute is broken on this machine, for every kernel and not for this package's.** Five attempts across four
> leases and two models all died at the first kernel with `Failed to prepare kernel for profiling`
> / `An error was reported by the counter measurement library: Unknown error on device 0`. The
> discriminating probe: the same failure happens on a **one-metric** (`gpu__time_duration.sum`)
> pass over `torch.randn(1024,1024).cuda()` — it fails inside `distribution_elementwise_grid`,
> before any kernel of ours is reached. It is not the metric list and it is not clock control
> (`run_ncu_moe_sm100.py` now passes `--clock-control none`, which it should have from the start:
> ncu's default locks the device to base clocks, and the bringup policy forbids changing clocks).
> Round four re-tried nothing here and made no counter-based claim either: every number in it is a
> build-and-time A/B inside one lease, or a witnessed cross-process sweep, or first-principles
> arithmetic that is labelled as such. So round three's FC2 claim rests on the in-build, in-lease,
> bit-identical A/B above and on the
> arithmetic in that revision's "Remaining gaps" item 2, not on a counter — stated here rather than left as a gap
> in the evidence.

**What it found that changed the code.** One correctness item: `gather_kernel` took the `uint4`
path whenever `hidden / 8 > 0`, but a row base is `row · hidden` elements in, so the load is
16-byte aligned only when **`hidden % 8 == 0`** — at an odd hidden size (H = 2052) the vector path
faults. Not a served shape and not a reachable one now. It also noted that the epilogue addresses
TMEM as `tmem_base + col` with lane 0 rather than OR-ing `(quarter·32) << 16` in; the hardware
derives the quarter from the warp on this part and the battery passes, so that stays as free
insurance not taken, exactly as round one concluded.

**What it found that is right and is not applied.** Its ranked first item is the one that matters:
FC2's work item is **delivery-bound, not epilogue-bound**, and the lever is bytes. Its own framing —
segment-group generations, and the round-one A-resident idea for Qwen's `K = 512` — is "Remaining
gaps" item 1 **as that revision numbered it — the resident-A scheduler, which this round built,
measured and rejected; see "Rejected variants"**. It also read the router's flat 58/77 µs correctly (one exposed memory latency per
chunk at a prefetch distance of one) and gave the arithmetic for a distance-2 fetch, and it
**corrected my reading of why the 8×8 tile lost**: at Qwen T = 8192 that build ran 512 blocks × 2
warps ≈ 7 warps per SM and CUTLASS's `128x128x16_3` runs 128 blocks × 8 warps ≈ 7 warps per SM, the
*same* occupancy, at 172 µs against 308. Warp count is not the difference; per-warp issue efficiency
is — CUTLASS fully unrolls its K-tile with fragment double-buffering, stages through `cp.async` so
there is no register staging, no STS and no convert in the thread's stream, and keeps fp32 operands.
That is a different kernel, not a tweak, and it is item 3.

**What was built from it and measured neutral — and what that tells us.** Both were one-line or
two-line changes it ranked second and third, and both are reverted:

| change | predicted | measured (Qwen T = 128 / T = 8192) |
|---|---|---|
| FC2 `STAGES = 6 → 8` at `BN = 64` (197824 B, fits) | −40 / −20 µs | 243.3 vs 243.5 / **627.8 vs 618.4** |
| FC2 skip TMEM quarters wholly past the tile's rows (warp-uniform) | −30 / 0 µs | 243.3 vs 243.5 / — |

(Those two were built together, so the T = 128 column is one measurement of both. They are
across-build, across-lease numbers, where anything under ~2 % is noise — which is exactly the
finding: two changes predicted at 15–30 % of the stage produced nothing resolvable, while the
eight-warp epilogue that preceded them produced 19 %.)

**The second of those is the discriminating measurement the first review asked for, by
construction.** At Qwen T = 128 an expert has ~4 routed rows, so three of the four TMEM quarters are
pad and that change removes ~75 % of the epilogue's `tcgen05.ld`s, `wait::ld` drains and tree work —
and nothing moved. Meanwhile *doubling the epilogue warps* was worth 19 % on the same stage. Those
two facts together say the epilogue's cost is its **serialized latency chain per live quarter**, not
the amount of arithmetic or TMEM traffic in it: eight warps halve how many chunk iterations any one
warp walks, whereas skipping dead quarters leaves quarter 0's chain exactly as long. With the tensor
pipe at 12.7 % and TMA delivery at ~43 GB/s per SM, what is left is the 192 KB per item. That is why
the epilogue-ablation builds round one asked for are no longer worth taking: the question they were
to settle is settled.

> **Half right, and the half that was wrong cost a round.** The two facts about the epilogue were
> exactly right, and the right conclusion from them is the one round three drew: a serialized latency
> chain is fixed by giving it something to run beside, which is what `G = 2` does for 24–29 %. The
> wrong half is the last sentence's "what is left is the 192 KB per item" — that number is the
> full-height A arithmetic applied to a row whose A-fetch box is 8 rows, so the item was 72 KB and
> TMA was running at ~16 GB/s per SM, and the resident-A scheduler built from it made FC2 *slower*
> at every row ("Rejected variants"). Two reviews in a row reasoned from a byte count that the
> package's own A-fetch ladder had already changed.

The third item, remapping the decode score kernel's warp from 32 consecutive experts of one token to
**4 tokens × 8 experts** (33 cache lines per load pair → 12), it priced at −13/−20 µs. Measured
−1.1 µs at Qwen T = 1, −0.9 at GLM T = 1, −0.3 to −0.7 elsewhere — all of which is **under the ~2 %
across-build, across-lease noise floor, so the honest reading is "no resolvable change"**, not a
small win; the `w` rows were evidently already resident and the wavefront count was not the binding
term. It is **kept** anyway: it is pure ownership, it is never worse in any sample, and it is a
strictly better access pattern at a larger `E` than either served model has. (The witnessed sweep,
where the shapes are comparable to 3.2 %, does put the decode shape at 10.4 µs at Qwen T = 1 against
12.1 before the remap — consistent in sign with the row measurement and equally at the edge of what
is resolvable.)

**Its remaining ranked list, unapplied, with its own estimates** (all guesses, and its first two
estimates this round were both wrong by more than their own size, so read them as a ranking and not
as a forecast): FC2 segment-group generations at `G = 4`/`BN = 64` (−130 µs at Qwen T = 128, −350 at
T = 8192); a register-double-buffered `fetch` with a full chunk unroll in the score tile (−45/−110);
`mechanics_kernel` holding the lane's keys in registers across the K rounds and spreading the
selected-set softmax over K lanes instead of lane 0 (−5 to −6 everywhere); the plan kernels on eight
warps; a templated `topk` in `combine` so its `float4` loads issue together (−15/−40 at prefill);
and the CUTLASS-shaped 128×128 score tile for `T·E ≥ 1M` (−100 to −130 at Qwen T = 8192). Its
discriminating measurements, in its order: PC sampling on FC1 and FC2 to settle what
`long_scoreboard` is charging; `lts__throughput` and `l1tex__m_xbar2l1tex_read_bytes.sum` on both at
prefill to settle whether ~8–9 TB/s is the L2 ceiling; and ncu on the score tile with
`smsp__issue_active` plus the shared-pipe utilisation to split its latency term from its
issue-efficiency term.

> **Round four settled four of those six and the scoreboard is worth keeping.** `mechanics_kernel`
> holding the lane's keys in registers: **right, and it is the round's cleanest win** (−4.8 to −18.9 µs,
> against its −5 to −6 "everywhere"). The plan kernels on eight warps: **right**, and it was the
> other reviewer's ranking over the gather that the measurement supported. A templated `topk` in
> `combine`: **right in sign, wrong by 3x in size and wrong about the floor** (−6.4 µs at GLM's
> largest row and nothing on Qwen, against −15 to −40, because Qwen was already four-wide and the
> stage is at 93 % of the machine's practical roof). And the CUTLASS-shaped 128×128 score tile at
> `T·E ≥ 1M`: **built, and it is the worst shape measured** — 340 µs flat against the 8×4 tile's 257
> at that row, and flat from 65536 outputs upward, which is a per-block latency nothing in either
> review's model predicted. Two are untouched: `G = 4` at `BN = 64` (ruled out on the round-three
> cost model) and the register-double-buffered `fetch`, which is what `SETS` already is and whose
> third depth measured null.

### Fable schedule review, round three

Two Fable subagents were given this round's sources, the new per-stage table, the `G = 2` A/B, the
resident-A negative result, the register and shared-memory facts, and five ranked questions. Neither
had a GPU. Both returned; one needed a nudge after a long silence. **They agreed, independently, on
the first item and on its mechanism**, and one of them made a prediction that was then measured and
held — which matters, because both earlier rounds' top estimates were wrong by more than their own
size.

**What they got right, and what was built from it.**

* *After `G = 2`, FC2's binding term is the per-warp epilogue chain, and the lever is warps per TMEM
  quarter — not ring depth, not more generations.* Both ranked this first. One gave the steady-state
  model: the item is `2 × max(mainloop per group + handoff, E₄)` where `E₄` is one warp's chain over
  its four chunk iterations, mainloop per group is 16 UMMAs ≈ 545 cycles and the item is ~6000, so
  `E₄` ≈ 3000 cycles ≈ 750 a chunk; the `G = 1` item at 8340 cycles then reconstructs from
  `E₈` ≈ 1250 a chunk. **Built: sixteen epilogue warps under a host rule** (see "Segment-group
  generations" above) — Qwen T = 32/128/2048 FC2 −12/−13/−6 %, and the rule keeps eight warps where
  measurement says it must.
* *The ring is not the limiter, and `STAGES = 9` will be null.* Stated in advance with the
  arithmetic: four stages per 3000 cycles is 61 GB/s of ring capacity against the 23 GB/s the item
  consumes. **Built and measured null**, and 9 % worse at Qwen T = 8192 ("Rejected variants").
* *`combine`'s slot loads are serial.* Both flagged it; both priced it at −30 to −35 µs at Qwen
  T = 8192. **Built: −10.5 µs** — right in sign and rank, optimistic by 3x.
* *`G = 4` at `BN = 64` loses.* The `1000·G + 4000` cost model is theirs and is why it is not built.
* *Three corrections to my own arithmetic, all accepted.* FC2's tensor percentage did **not** double
  with `G = 2` — the tensor cycles per item are unchanged and only the item shrank, so it is ~18 %,
  not ~25 %. My FC1 DRAM reading was confirmed at both Qwen rows (6.6 and 6.4 TB/s, ~80 % of roof,
  44–46 GB/s per SM, which for a 256-byte-promoted TMA stream is near the practical ceiling). The
  GLM T = 8192 FC1 number was confirmed at 14.4 TB/s of L2→SMEM — **and then used against me**: 97
  GB/s per SM there proves the fabric is not what holds FC2 at 23 GB/s per SM, so FC2's limiter is
  inside the SM, which is the first item.
* **My explanation of the resident-A loss was wrong and theirs is right** — tail quantization, not
  DRAM locality. Their arithmetic reproduces all four measured regressions; mine predicted the loss
  to grow with traffic and the least-traffic row lost the most. Recorded in "Rejected variants".
* **The `cta_group::2` rejection above conflated two mechanisms** — a cross-pair multicast with an
  intra-pair operand split. Corrected there.

**What they got wrong.** The dispatch gather's eight-deep unroll was priced at −46 µs and measured
null; the other reviewer had ranked the **plan kernels** above the gather in that stage, and the
measurement supports that ranking instead.

**Correctness (the question that matters most).** Both traced the `G = 2` handoff and the router's
two staging register sets and **found nothing wrong**. One enumerated what it checked, which is
worth keeping as the scope of the claim: the `gen`/`use` parity algebra on both sides and why no
parity aliasing is possible (the issuer cannot run two uses ahead on one generation); the barrier
init counts and that every epilogue thread arrives outside `row < end`; that generation `g` owns
TMEM columns `g·256 … g·256+255`, disjoint; that the producer's ascending K sweep matches the
issuer's per-group `seg` and that `scale = 0` at every segment start; that `part[ci][i]` is written
and read under the same `row < end` for the same row at constant indices; the `wait::ld` /
`before_thread_sync` / `after_thread_sync` ordering; that `leaf_tree<4>` twice plus one `__fadd_rn`
is bit-for-bit `leaf_tree<8>`; the 64-row box's `expect_tx`; the router's set invariant at every
`SCORE_STEP`, including the odd, even and `nch == 1` tails, and that the set index is a literal at
every site. One **hygiene** item, not a bug and not applied: all 256 (now 512) epilogue threads
arrive individually on `acc_empty`, where one arrival per warp behind a `__syncwarp` would do, which
is the pattern CUTLASS's UMMA consumer pipelines use. A standing rule they also named: `umma_arrive`
is executed by all 32 lanes of warp 1 against count-1 barriers and works only because
`tcgen05.commit` is warp-collective with one arrival — never elect a subset of lanes for it.

**Their ranked list that is not applied** is now "Remaining gaps" items 4–7 (the three above them
were applied in round four and are recorded as closed there), with their estimates
attached and marked as estimates. Two of their suggestions are worth naming here because they cost
nothing to try: a **zero-build discriminator** for FC2's remaining term — run the existing
`ISOEXEC_MOE_SM100_GRID=74` against the default 148 and see whether the stage time doubles (depth- or
latency-limited) or barely moves (TMA-op-rate-limited), which is the question ncu would otherwise
answer — and `prefetch.tensormap` on the four A descriptors and the B descriptor once per CTA, which
is one instruction outside every loop. Neither was run; both are free.

Neither review found a correctness item this round.

### Fable schedule review, round four

A Fable subagent was given this round's `route_score` sources, the whole witnessed shape sweep (the
twelve shapes built across the two sweeps, at eight output counts), the register and shared-memory facts from
`cuobjdump` on the shipped build, the FFMA floors, the baseline SGEMM's own times and kernel names,
and five ranked questions. It had no GPU and was told not to run or edit anything. The questions are
recorded here whether or not they were answered, because they are the shape of what this round could
not settle:

1. **Qwen T = 8192 is 260 µs with 8×4 against a 189 µs LSU bound and a 126 µs FFMA floor, i.e. 74 %
   of its own bound and 48 % of the machine. CUTLASS's `simt_sgemm_128x128x16_3` reaches 74 % of the
   FFMA floor on the same problem with 8×8 per thread at the SAME ~7 warps per SM my 8×8 shapes have,
   and all three of mine lost. Why?** With the two candidate remedies priced: a separate exact
   bf16→fp32 pre-pass plus `cp.async` (≈15 µs of extra traffic, 94 % pipe ceiling, but double the
   operand bytes every block re-reads from L2), or a bf16 shared stage read as `LDS.128` = 8 elements
   with the upconvert in the inner loop (512 FFMA + 128 convert + 16 LDS per eight-element group at
   8×8, so issue-bound at ~78 % rather than LSU-bound at 94 %).
2. **Why is the 128×128 tile of 256 threads flat at 331–340 µs from 65536 outputs to 2097152**, where
   one block alone should be ~73 µs? And how would I tell its candidates apart — 128 chunk iterations
   at `CH = 16` behind 8 warps, the `TC = 16` lane fan-out against an 80-byte row pitch, the `place`
   double store — **without ncu**, which is broken machine-wide?
3. **Is the round-three ring argument what kills `SETS = 3`**, and can the cover be stated in cycles
   per shape so the depth becomes arithmetic rather than a measurement?
4. **The two 524288-output rows are 88–100 µs against a 31.5 µs floor and `tile32` against `t84w` is
   a tie there.** Is there a block shape better than both at that size, and is the lever the register
   tile at all or the number of resident blocks per SM? (Occupancy there is grid-limited, not
   resource-limited: `tile32` at 19456 B admits six blocks per SM at 64 threads.)
5. **What binds the one-thread-per-output shape AND `t22` to the same ~36 µs at 32768 outputs**, when
   `t22` moves 21x fewer operand bytes? Anything to get, or should the row be written off?

Plus: anything wrong in the shipped kernel, anything wrong in the pipe model above (16 clocks of an
SMSP's shared-pipe share per LDS.128, one clock per FFMA warp-instruction, ceiling
`TM·TN/(4·(TM+TN))`), and any latent correctness problem rather than a speed one. Nothing that splits
the hidden axis was admissible and it was told so.

**Mid-review, question 5 was answered by measurement instead** — both of that shape's levers were
built and both are worse (`kUnroll = 16` null, `blockDim = 128` +11 %; "Rejected variants") — and the
numbers were sent to it so its answer could not rest on either.

**What it returned, and it is the most productive review of the four because almost all of it was
then measured.** It needed two nudges after long silences, as round three's second reviewer did.

**Its three corrections to my arithmetic, and two of the three are right.**

1. *The LSU/FFMA ceiling assumes the two pipes are busy simultaneously, and a bursty single-warp
   stream cannot deliver that.* At `UNR = 1` a group is 16 LDS.128 back to back, then ~30 cycles of
   LDS latency, then 256 FFMA, and `#pragma unroll 1` forbids ptxas from hoisting group *g+1*'s loads
   above group *g*'s arithmetic. Fully serialised the cost is `4(TM+TN) + TM·TN` rather than
   `max(...)`, so the *effective* ceiling for an `UNR = 1` shape is
   `TM·TN/(4(TM+TN)+TM·TN)` — **50 % at 8×8 and 40 % at 8×4, not 94 % and 67 %** — and it points out
   that this is exactly where my 8×8 numbers sit (t88 274 µs and t88w 262 against a 146 µs quantised
   floor is 53 % and 56 %). **Accepted**: it is the only account offered of why three 8×8 shapes all
   landed near 8×4 rather than near their pipe bound, and it explains `UNR` mattering at all.
2. *I am not charging wave quantisation.* 512 blocks on 148 SMs is 3.46 per SM, so 68 SMs run four and
   the kernel ends when they do: the FFMA floor for that grid is `126 × 4/3.46` = 146 µs and `t84w`'s
   LSU bound is 218 µs, not 189, which makes it 84 % of its real bound rather than 74 %. **Accepted
   as arithmetic** — and then **refuted as a lever**, see below.
3. *The 73 µs per-block floor I quoted for the 128×128 tile is wrong by 2x* — 8 warps on 4 SMSPs is
   two warps per FFMA pipe, so one block's floor is 146 µs and the unexplained factor is 2.3x, not
   4.6x. **Accepted.** It also checked the bank geometry I suspected and cleared it: at an 80-byte
   pitch an 8-lane phase group lands on 16-byte segments `(5r) mod 8` = {0,5,2,7,4,1,6,3}, which is
   conflict-free, and the `xs` reads at `TR = 16` are broadcasts. The one conflict it found is a
   2-way `STS` in `place` at `kXItems = 1`, worth ~2k cycles in total.

It also **traced the double-buffer protocol and found it race-free** (buffer `(k+1)&1` was last read
by step *k−1*'s compute, behind the barrier at the end of step *k−1*), and confirmed that the "cost
is per lane, not per unique address" correction this file already carries is right, because the
128 B/clk limit is the return path to the register file.

**The one correctness item, and it is applied.** `score_thread_kernel`'s `vec` predicate tested
`H % 8` and both row strides but **not the 16-byte alignment of the `x` and `w` base pointers**,
unlike the tile kernel which has tested both since it was written. `ops.route_score` admits a sliced
view — it only requires `stride(1) == 1` — so `x[:, 4:]` with a matching `H` would take the `uint4`
path on an 8-byte-aligned base and fault. Two comparisons, once per thread, outside the loop. This is
the same class of item round two found in `gather_kernel`, and it is why this round has two digests.

**Its five ranked cheap items were built and measured. Four of them refute their own premise.**

| its item | its estimate | measured |
|---|---|---|
| `t84` (64×32, 64 thr, 8×4) at `MB = 7`, so 1024 blocks fit 1036 slots | ~225 µs from 260 at Qwen T = 8192 | **266.4 µs** — no better than `t84w`'s 259.9 |
| `t84u`: 8×4 with two h-groups in flight (`UNR = 2`, `MB` 4 → 2) | 10–15 % on the 262144–524288 rows | **85.3 µs** at 524288 against `tile32`'s 90.2 (−5 %) but **280.7** at 2097152 against 259.9 (+8 %), and 83.7 against 59.0 at 262144 |
| `SETS = 3` on `t22` and `t42` at 65536–131072 outputs | 25–35 % | **null**: `t22d` 34.5 against `t22` 34.5, `t42d` 44.4 against `t42` 43.7 |
| `t44n`: 4×4 in a 32×16 block of **one warp**, so 1024 blocks and no cross-warp barrier | ~10 % from quantisation alone at 524288 | **88.6 µs** against `tile32`'s 90.2 — a tie |
| the `x`-only / `w`-only discriminator on the thread shape | would settle whether Qwen T = 128 is L1-wavefront-bound | not run; the two levers it was to choose between were both already measured worse |

All five are **removed**, and the digest was restored byte-for-byte after each. What the table says,
taken together, is that **the wave-quantisation reading is arithmetically right and operationally
dead**: `t84` at seven blocks per SM removes the quantisation the review identified and gains nothing,
`t44n` removes it a second way (1024 single-warp blocks, 6.9 per SM, no cross-warp barrier at all) and
gains nothing, and the one shape that did move — `t84u` — moved by giving the 8×4 tile two h-groups in
flight, which is the *first* correction, not the second. And `t84u` is not taken, because the
threshold is keyed on output count and cannot separate the two 524288 rows: it is −4.9 µs at Qwen
T = 2048 and +1.2 at GLM T = 8192, i.e. **net −3.7 µs across two rows for a seventh gated shape**,
inside the 2.7 % witness spread of that sweep. That is recorded rather than taken, so the next round
can take it deliberately with the interleaved-loop change it belongs to.

**Its remaining list, unapplied, in its order.** A **bf16 shared stage fed by `cp.async`, read as
`LDS.128` = 8 hidden elements with the upconvert in the inner loop**, no register staging at all, a
four-deep ring, `CH` back to 32 and an interleaved group loop with fragment double-buffering: it ranks
this first over the fp32 pre-pass and gives the arithmetic — 16 LDS + 128 converts + 512 FFMA = 656
issue slots per 512 FFMA at 8×8, so a 78 % issue cap, but the shared pipe drops to 50 % load and is no
longer co-critical, which is what makes the burst penalty of correction 1 go away; ~220 registers
double-buffered, 12.8 KB a stage so a four-deep ring is 51 KB. Its estimate is **~215 µs at 8×8 and
~240 at 8×4 for Qwen T = 8192, and ~65–72 µs on the 524288 rows**. The fp32 pre-pass it ranks second
and prices honestly at ~21 µs of extra HBM traffic plus a 67 MB scratch, keeping the 94 % cap, and
concludes the two are within its own error bar of each other — while noting that the baseline's
170 µs CUTLASS number also excludes exactly this cast. Third is the interleaved group loop on the
existing fp32 stage for the 4×4 shapes, which is what `t84u` tested at 8×4. It also asks for a
**`clock64` instrumentation build** — one warp per block stamping group boundaries and each fetch's
first use — as the replacement for the counters ncu cannot give: that would measure the load-to-use
latency its `SETS` argument needs (it believes this file's "600–1000 cycle warm L2 hit" is too low for
a part with a split L2) and would show the lockstep of correction 1 directly. Those three are
"Remaining gaps" item 3.

**Where it could not answer.** It says so explicitly for Qwen T = 128: it can price an L1-wavefront
floor of ~24 µs (1024 warps × 512 LDG.128 × 12 lines / 148 SMs at one wavefront a clock) and a
dependent-FFMA-chain floor of ~4.6 µs per output that makes the 2.0 µs FFMA floor unreachable by any
shape, but it cannot pin the row further from the evidence given. It also flagged that my
`kUnroll = 16` build "almost certainly spilled" and that the null might be spill-masked — **it did
not**: `cuobjdump` puts that build at 234 and 219 registers with zero stack frame, which is recorded
here because it is the one place the review guessed at a fact that was already measured.


## Determinism relations gated

`tests/moe_relations_gpu.py`, the battery `core/registry.TWIN_PROOFS` names for
`moe.route.sorted_topk`, `moe.combine.korder_fp32` and `moe.expert_mlp.segment_tree_glu` on
sm100. Every equality is an integer-view comparison; a tolerance would not be a proof.

**Result: 216 battery checks and 35 collected tests, 0 failures, every phase on a lease the
occupancy monitor reported uncontaminated with exit 0**, against one kernel digest
(`_extension.profile_digest() == faff866c9015e1db`, CUTLASS 4.3.4 from
`/home/akj2/flash-attention/csrc/cutlass/include`), earned in full after the last source change
(round five's earlier digests, `7c1708eb20afeb64` and `92b4bfb7deb3c234`, were intermediate builds that
carried rejected variants and were never gated). The count moved from 195 to 216 (the phase counts in the superseded table did not sum
reliably, so 216 is the sum of the table below). Added this round: the `router` phase's
`(E, k) = (32, 8)` dense-reference case (+2), the `dispatch` phase's `(400, 64, 4)` shape that lands
in the 1024-thread fused band (+6, 44 in all), `width`'s EP8 shard geometry `(2048, 32, 512, 8, 8)` at
T = 1024 (+3), and `groups`' `FC2BN = 128` children, pinned and host-rule (+4). Receipts: lease reports
`rl6/lease-bat-<phase>-<n>.json`, logs `rl6/bat-<phase>-<n>.log`; the accepted lease of each phase is the
last exit-0 attempt, earlier exit-75 attempts (dispatch x2, groups x3) were discarded and re-taken.

**The 216 is a sum over per-phase leases, not one end-to-end run.** Each phase ran in its own lease:

| phase | checks | GPU UUID | lease report |
|---|---|---|---|
| pytest `tests/` | 35 tests | `GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455` | `lease-bat-pytest-1.json` |
| `router` | 22 | `GPU-f8a4f1df-8b46-4cbf-3244-a33b90e06aa9` | `lease-bat-router-1.json` |
| `dispatch` | 44 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-dispatch-4.json` |
| `experts` | 80 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-experts-1.json` |
| `shared` | 4 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-shared-1.json` |
| `ftz` | 8 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-ftz-1.json` |
| `width` | 21 | `GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455` | `lease-bat-width-1.json` |
| `afetch` | 6 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-afetch-1.json` |
| `groups` | 20 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-groups-4.json` |
| `grid` | 8 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-grid-1.json` |
| `padding` | 1 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-padding-1.json` |
| `accuracy` | 2 | `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` | `lease-bat-accuracy-1.json` |

| Relation | How it is gated | Result |
|---|---|---|
| Router selection and probabilities equal the dense fp32 reference | `stable_topk` + `softmax_rows` on rows carrying exact ties, NaN, −inf, fp32-max and subnormals, at (E, k) = (8,2), (64,4), (256,8), (256,1); and the sigmoid/no-aux program against its own reference at (64, 4) with a correction bias and a routed scale of 1.8 | **pass**, 8 checks (4 (E,k) pairs x selection + probabilities) and 2 for the sigmoid/no-aux program |
| Selection survives +inf and NaN | compared on integer expert ids, because a selected +inf makes the softmax `exp(inf − inf)` and NaN *payloads* are a claim about libm, not about routing | **pass**, 2 checks |
| A token's logits are independent of batch composition and position | row 17 of a 1024-token batch against the same token alone and against the batch reversed | **pass**, 2 checks; and within 1e-5 of fp64 relative to the logit scale |
| Dispatch slots are exact integer ranks, canonical by token id | offsets, `inverse`, `restore`, the canonical `combine_rows` and the tile plan against a stable counting sort, at T = 1, 32, 129, 2048, 3000 across E = 8, 64, 256 — covering both the fused single-block plan and the multi-block one | **pass**, 20 checks (offsets, restore, inverse, combine_rows, tile plan at 5 shapes) |
| Empty experts are bypassed | no tile names an expert with zero rows | **pass**, 5 checks |
| Gathered rows are the token's bytes | against `index_select` | **pass**, 2 checks |
| FC1's epilogue is the declared rounding schedule | `fc1_glu == activation(fc1)` bitwise, and the probability product is the only difference from the unweighted form | **pass**, 8 checks over 4 geometries (bf16 x3 + fp16), plus 4 stating the plain-torch transcription agrees on >99.9% of elements |
| FC2 is the balanced tree over rounded segments | `fc2(leaves=L)` against the tree over L separately computed, separately rounded segment roots | **pass**, 4 checks |
| ETP cuts only at segment nodes | two per-rank subtree roots fold to the single-rank root | **pass**, 4 checks |
| A token's expert output is independent of the rest of the batch | every slot of one token, alone and inside 512 tokens | **pass**, 22 checks (every slot of one token at 4 geometries) |
| …and of within-expert row placement | the batch permuted, so the token's row inside its expert moves | **pass**, 4 checks |
| Combine is the fp32 chain in canonical slot order with one rounding | against the chain in torch | **pass**, 8 checks (the fold, and the combined token under a permuted batch) |
| EP: per-rank rows equal single-rank rows, and the home-rank fold equals the single-rank combine | experts partitioned across 2 and 4 ranks | **pass**, 16 checks (EP2 and EP4 x rows and fold x 4 geometries) |
| Repeat launches and graph capture/replay equal eager | same plan, three launches and one captured graph | **pass**, 12 checks |
| The router's SIX score shapes are ONE program | `ISOEXEC_MOE_SM100_SCORE` pins each of the one-thread-per-output shape and the five register tiles (2x2, 4x2, 4x4 at two block widths, 8x4), one process each, and the logits are compared bitwise AT ONE GEOMETRY -- in every band of the `T*E` ladder (E=64/T=1024, E=256/T=256, E=256/T=64), with partial tiles in both axes against block heights of 16, 32, 64 and 128 (T = 70, E = 33 not 32-aligned), and with a row stride that is not a whole number of 16-byte loads, which is what selects the scalar staging path in all six | **pass**, 5 checks |
| The column tile width is a scheduling knob | `ISOEXEC_MOE_SM100_FC1TILE` pins the narrow (32-wide) and wide (128-wide) FC1 tiles, one process each, at T = 1, 8, 64 on both models' geometry -- and the FC2 built on each; plus the structural check that the host-chosen width equals the always-wide raw projection through the standalone epilogue | **pass**, 18 checks |
| The FC2 segment grouping and the epilogue width are shapes, and the two groups are the declared tree's own two subtrees | `ISOEXEC_MOE_SM100_FC2GROUPS` and `ISOEXEC_MOE_SM100_FC2WARPS` pin the one-pass eight-accumulator evaluation against the two four-accumulator ones on eight and on sixteen epilogue warps, one process each, at four geometries (both models, a 4-row and a 64-row expert, and a small adversarial one) — the `((l0+l1)+(l2+l3))` and `((l4+l5)+(l6+l7))` halves are computed a whole mainloop apart and added with the tree's own `__fadd_rn`, and which warp reads which TMEM column chunk moves under the second switch | **pass**, 16 checks |
| The A-fetch height is ownership, not arithmetic | `ISOEXEC_MOE_SM100_AROWS=full` forces the full 128-row box against the per-tile short one (four rungs now: 8, 32, 64 and 128 rows), at three geometries including a 4-row and a 64-row expert, one process each | **pass**, 6 checks |
| The output is independent of how many workers ran | the persistent grid forced to 1, 7, 64 and 297 CTAs, one process each | **pass**, 8 checks |
| Padding is explicit | nothing outside the routed rows is written | **pass**, 1 check |
| The whole routed forward is accurate | the maximum absolute error against the output scale, under 4e-2 of an fp64 reference at both geometries (bf16 operands) | **pass**, 2 checks |
| The shared expert is row- and batch-invariant | one token's output alone, at position 5000 of 8192, and in a batch of 8, against the batch of 8192 — the claim `ops/moe/tests/shared_expert_biteq_gpu.py` makes for sm90's `eager`, and the one this package's `torch.mm` projections put at risk | **pass**, 3 checks -- `torch.mm` IS row- and batch-invariant at these widths -- plus 1 for fp64 accuracy |
| Subnormals survive where the compilation profile is what keeps them | the router's `e / sum` on a massive-activation row (one logit ~100 above the rest, so every other `exp(x − max)` underflows) and the combine's fp32 chain over subnormal rows. Each case reports how many of the REFERENCE values are subnormal and **fails when that count is zero**: `moe_sm90/tests/_ftz_check.py`'s vacuity rule, that a check which would also pass with the protection deleted proves nothing. The FC1 SiLU is deliberately NOT checked — its declared divide is `__fdividef` (`div.approx.f32`), whose own subnormal behaviour is part of the operator the recipe names, not of the compilation profile | **pass**, 8 checks; 768, 1792 and 32768 subnormal reference values respectively, so no case was vacuous |

### What the declarations claim

`spec.py` names seven records across the five seams (six recipes plus the unfused expert-MLP member):

| class | members on this arch | how the claim is recorded |
| --- | --- | --- |
| `moe.expert_mlp.segment_tree_glu` | `sm100_tcgen05_v1` (GLU epilogue fused into the grouped GEMM) and `sm100_tcgen05_unfused_act_v1` (raw FC1 projection plus the standalone `activation` kernel) | `twin_class` ON both records. The battery proves `fc1_glu == activation(fc1)` bitwise at every served geometry, which is exactly the equivalence the class names, so the class is self-sufficient on sm100 |
| `moe.combine.korder_fp32` | `sm100_gather_korder_v1` only; the other member is sm90's `pik_leaf_tree` | `TWIN_PROOFS[class]` names this battery. NOT on the record — see below |
| `moe.route.sorted_topk` | `sm100_fused_topk_v1` only; the others are sm90's `deterministic_sorted_topk` and `fused_o2` | same |

`ops/moe/spec.py` is lazy: `ops/_dispatch.family_impls` rebuilds the family's declarations from
whichever package the **live** arch selects, and `_assert_proven` refuses a selected package that
declares any impl whose `supported_archs` omits that arch. So on a B200 the moe registry holds this
package's records and nothing else, and the sm90 member of a shared class cannot be declared beside
ours. A `twin_class` field on our record would therefore read as a class with exactly one member,
which `core/tests/test_op_gate_alignment_cpu.py` correctly refuses. The equivalence is real and it
is recorded where it is checkable — `TWIN_PROOFS` lists this battery per class, which is what
`gdn.cpr` does for the same reason — and `spec.WHY_NO_TWIN_FIELD` says so where the records are.
Expressing a cross-arch class **on** the records needs registry vocabulary that does not exist; that
is "Remaining gaps" item 12 (the wiring item).

**Four CPU gates are red on this branch and none of them is this package's.** Re-checked against
this digest: `test_op_gate_alignment_cpu.py::test_claims_have_colocated_tests` now reports exactly two
paid debts, both `collectives.row_parallel`'s (`pik_tree` and `pik_tree_rs`), which the collectives
agent's new `pik_tree_sm100_multirank_battery_gpu.py` paid — the three moe sm90 entries the previous
revision blamed are found by the scan and are no longer flagged, so **that half of the item is
resolved and the README's earlier account of it was stale.** The other three reds are
`test_every_equivalence_claim_has_a_counterparty` and
`test_regions_are_registered_with_their_production_implementations`, both naming
`attention.core.gqa`/`attention.core.mla`'s sm100 ids, and
`test_gpu_battery_manifest_cpu.py::test_manifest_covers_every_battery_file`, which names four
uncollected battery files under `ops/attention`, `ops/embed`, `ops/mlp` and `ops/residual`. All four
belong to other in-flight packages; `moe` appears in none of the four messages. The 214 other CPU
checks in `checks/tests`, `core/tests`, `ops/tests` and this package's `test_contract_cpu.py` pass.

## Rejected variants

Round five added four (numbers in "Round five"; all reverted to source that does not contain them):

* **`STAGES = 9` at 16 epilogue warps (Fable round five item 1a), which had been shipped as the
  default and was reverted.** FC2 +0.6..+3.5 % at Qwen EP1, +13 % at EP8 T = 4096, +9 % at T = 8192
  (`rl/ab-stages.json`, round 5's earlier digest). The review's model A (Little's law on the TMA
  stream) is refuted at 16 warps: deepening the ring does not shorten the item.
* **An L2 prefetch prologue in `score_tile_kernel` (`prefetch.global.L2` over the block's `x` and `w`
  slabs, `ISOEXEC_MOE_SM100_SCOREPREFETCH`).** Route -11.0 / -6.6 / -15.5 / -4.3 % at four rows but
  +4.3 % at Qwen EP1 T = 4096 and +2.2 % at GLM EP1 T = 8192 (`ab-c5b.json`): the rule needed >= 3 %
  at four rows and worse than 2 % at none. It also cost a 24-byte spill in the pinned `tile` shape.
* **The narrow FC1 tile at the EP8 shard (`E * ceil(rows / (128 E))` item estimate).** Narrow is
  +35 % (Qwen EP8 T = 8192), +79 % (T = 16384), +80 % (GLM EP8 T = 8192) and +24 % at the Qwen EP1
  control (`ab-c6.json`); the wide tile's two-wave edge is cheaper than four times the UMMA count.
* **`G = 4` at `BN = 128` for thin experts.** FC2 -3.6 / -3.8 / -5.6 % at Qwen EP1 T = 256 / 512 / 1024
  (the rule wanted -5 % at each), +11.3 % at Qwen EP8 T = 4096 (`ab-c7.json`); 88 registers and no
  spill at 640 threads, bit-identical by the `groups` child that was deleted with it. (It is -18.7 %
  at GLM EP1 T = 2048; see "Remaining gaps".) `FC2BN = 32` (+30..+75 % at Qwen) and the FC2 thread-
  versus-warp arrival switch (null, `rl/ab-arrive.json`) were also deleted.

* **The 8×8 router register tile, built at three block shapes and beaten by 8×4 at every one.** The
  pipe arithmetic says 8×8 is the only thread tile whose LSU bound is not above the FFMA floor
  (16 LDS.128 against 256 FFMAs per four-element `h` group, i.e. balanced, against 8×4's 1.5x), and
  CUTLASS's own `simt_sgemm_128x128x16_3` reaches 74 % of the FFMA floor on this exact problem at
  8×8 and ~7 warps per SM. Three shapes were built — 64×64 at 64 threads, 128×64 at 128, 128×128 at
  256, all `CH = 16` because `CH = 32` at 8×8 needs 255 registers, the hardware maximum, and spills —
  and all three lost, at every size:

  | outputs | `t84w` (8×4) | `t88` (64×64) | `t88w` (128×64) | `t88x` (128×128) |
  |---|---|---|---|---|
  | 131 072 | 92.0 | 164.3 | 155.2 | 331.7 |
  | 524 288 | 94.4 | 166.1 | 174.9 | 333.2 |
  | 1 048 576 | 144.5 | 173.0 | 159.6 | 337.6 |
  | 2 097 152 | **257.2** | 274.1 | 261.6 | 340.5 |

  The informative part is that **`t88x` is flat at 331–340 µs from 65536 outputs to 2097152**, where
  one block alone should be ~73 µs (128×128 outputs × 2048 `h` = 131072 FFMAs per thread at one per
  clock). A 4.6x per-block latency that does not shrink with more blocks is not a bandwidth or an
  occupancy fact; the candidates are the 128 chunk iterations `CH = 16` produces with a
  `__syncthreads` each behind only 8 warps, and the `TC = 16` lane fan-out against an 80-byte row
  pitch. Not resolved, and ncu is unavailable to resolve it (see round two's note). The shapes are
  **removed rather than kept unselected**, on this package's usual rule.
* **A third staging register set (`SETS = 3`) — built, measured null or worse at every shape and
  every size.** `t84s3` against `t84w`: 90.2 vs 92.0 at 131072 outputs, 143.2 vs 144.5 at 1048576,
  and **288.0 vs 257.2 at 2097152**; `t88s3` against `t88`: 150.6 vs 164.3, 163.3 vs 173.0, 269.8 vs
  274.1. Read the first two columns as ties inside the 1.7 % witness spread and the last as a real
  12 % regression. The arithmetic says why, and it is the same shape of argument the round-three
  review used to predict the FC2 ring's null in advance: one chunk of a 4×4 tile at `CH = 32` is
  8 groups × 72 instructions ≈ 576 cycles and one chunk of an 8×4 tile is 8 × 140 ≈ 1120, so **two**
  sets already cover 1150 and 2240 cycles against the ~600–1000 a warm L2 hit costs. A third set
  buys cover that is not needed and costs 16–32 registers, which at `t84w`'s 128 already forces the
  launch bound down. The `SETS = 3` code path stays (it is eight lines of `if constexpr` and no
  shipped shape instantiates it) because it is the mechanism behind a measured negative.
* **A 64-thread 8×4 tile (`t84`, block 64×32) instead of the 128-thread one.** It wins at 1048576
  outputs (139.8 against `t84w`'s 144.5, a 3 % tie) and **loses at the row that matters** (291.9
  against 257.2 at 2097152), where its 1024 blocks of two warps balance worse across 148 SMs than
  512 blocks of four. Removed.
* **Five more shapes from the round-four review's ranked list — built, measured, and none of them
  resolves.** Microseconds, one witnessed sweep, one lease, five samples a point, witness spread
  2.7 %; the shipped winner for each size is in the last column:

  | outputs | `t84` MB=7 | `t84u` (8×4, UNR=2) | `t42d` (SETS=3) | `t22d` (SETS=3) | `t44n` (1-warp 4×4) | shipped |
  |---|---|---|---|---|---|---|
  | 65 536 | 88.3 | 82.1 | 43.9 | 34.5 | 52.3 | `t22` 34.5 |
  | 131 072 | 88.5 | 83.0 | 44.4 | 45.9 | 53.2 | `t42` 43.7 |
  | 262 144 | 89.4 | 83.7 | 64.4 | 71.1 | **58.4** | `tile32` 59.0 |
  | 524 288 | 97.6 | **85.3** | 131.0 | 125.2 | 88.6 | `tile32` 90.2 |
  | 2 097 152 | 266.4 | 280.7 | 380.2 | 480.9 | 369.1 | **`t84w` 259.9** |

  `t84` at seven blocks per SM was the review's own first-ranked item and its cheapest: 1024 blocks
  into 1036 slots removes the wave quantisation it had correctly identified, and it **gains nothing**
  (266.4 against `t84w`'s 259.9). `t44n` removes the same quantisation a second and independent way —
  1024 single-warp blocks, 6.9 per SM, no cross-warp barrier at all — and is a **tie** (88.6 against
  90.2, 58.4 against 59.0). `SETS = 3` on the two small-tile shapes, which the review priced at
  25–35 % because their cover is only one warp deep, is **null** (34.5 against 34.5, 44.4 against
  43.7), which is the second independent confirmation that this kernel's prefetch distance was never
  the limiter. Only `t84u` moved, and only at one size: **−5 % at 524288 and +8 % at 2097152**, which
  is the review's *other* correction (a bursty `UNR = 1` group loop cannot keep both pipes busy) and
  not the quantisation one. It is not taken because the threshold is keyed on output count and cannot
  separate the two rows that sit at 524288: −4.9 µs at Qwen T = 2048 against +1.2 at GLM T = 8192 is
  **net −3.7 µs across two rows** for a seventh gated shape, inside that sweep's own witness spread.
  All five removed, the digest restored byte-for-byte.
* **Both obvious levers on the one-thread-per-output shape at 32768 outputs — built, measured, and
  both worse.** This is Qwen's own `T = 128` row, where `score_thread_kernel` is 36.4 µs against a
  2.0 µs FFMA floor and is the largest single term in the one row still behind the baseline, so the
  two discriminators the previous revision's gaps list named were taken:

  | variant | what it changes | Qwen T = 128 | Qwen T = 256 | GLM T = 128 |
  |---|---|---|---|---|
  | shipped | `kUnroll = 8`, `blockDim = 32` | **36.4** | **81.4** | **14.4** |
  | `kUnroll = 16` | 512 B of operands in flight a thread instead of 256 (234 registers, no spill) | 36.8 | 80.4 | 18.3 |
  | `blockDim = 128` | four warps a block instead of one, a quarter of the blocks | 40.5 | 97.5 | 21.3 |

  **Neither lever is the binding term**, and that settles what the term is by elimination: the
  round-one review's model of this kernel was "how many of its operand bytes are outstanding", and
  doubling that does nothing here, while coarsening the block granularity — the change that took
  T = 1 from 44 to 12 µs two rounds ago — costs 11 %. What is left is that 32768 outputs is **2.0 µs
  of arithmetic**: the thread shape's own L2 floor is ~18 µs (32768 threads × 8 KB of bf16 operands
  = 268 MB at ~15 TB/s) and `t22`'s own LSU bound is also ~18 µs on 64 blocks, and **both measure
  ~36**, i.e. each sits 2x above a different structural bound at 6.9 and 1.7 warps per SM
  respectively. A problem this small is latency from end to end, and no register tile and no
  unroll changes that. Both variants are **reverted** and the digest restored byte-for-byte, so the
  battery earned above stands; the row is reported as closed at ~36 µs in "Remaining gaps".
* **An unrolled loop over the staging-register-set index in the score prologue.** Replacing
  `if constexpr (SETS > 1) fetch(1, CH);` with `#pragma unroll for (s = 1; s < SETS; ++s) fetch(s,
  s*CH)` cost `tile32`, `t22`, `t84w` and `t88x` a 16-to-24-byte spill each, even though the
  unroller does turn `s` into a constant. The same trap the generic-lambda stepper fell into: an
  `auto Sc` template lambda carrying the set index as `integral_constant` also spilled, in six of
  the ten instantiations. The literal form is the only one ptxas keeps in registers, which is a
  sharper version of what the file already said about runtime indices.

* **A global leaf tensor for FC2 plus a leaf-reduction launch.** `L × R × H` in the operand
  dtype is 2.1 GB at Qwen's 8192-token prefill against the 537 MB the in-TMEM tree writes, and
  it adds a launch and a pass. Thin experts are exactly the case dtir.md §5 says flips the
  register rule, so the tree belongs on-chip.
* **Folding the combine into the FC2 epilogue.** It needs token-major ownership and a token's
  k slots live in k different experts' row ranges. Atomics would fix it and are admissible only
  at `k = 2`, which neither served model is.
* **An atomic combine at any k.** With three or more contributors the arrival order *is* the
  bits.
* **`BN = 128` for FC2 at `L = 8`.** Eight accumulators of 128 columns is 1024 TMEM columns,
  twice what exists.
* **A deeper B ring at `G = 2` (`STAGES` 6 → 9) — built, measured, null, and predicted null.**
  9 × 24576 + 64 × 23 = 222656 bytes, which fits. FC2 moved 110.0 → 110.7 µs at Qwen T = 32,
  175.1 → 175.6 at T = 128, 180.8 → 181.6 at T = 2048 and **446.5 → 487.7 at T = 8192**, i.e. null
  everywhere and 9 % worse at prefill. This is recorded not because it is surprising — `STAGES`
  6 → 8 was already measured null one round ago at `G = 1` — but because the round-three review
  **predicted this exact null in advance and gave the reason**: with the epilogue chain at ~3000
  cycles a group, four stages per 3000 cycles is 61 GB/s of ring *capacity* against the 23 GB/s the
  item consumes, so the ring was never the limiter and deepening it only lengthens the tail. Given
  that both earlier rounds' estimates were wrong by more than their own size, a correct prior
  prediction is the reason its other items were taken seriously.
* **An eight-deep unroll in the dispatch gather — built, measured, null.** One `uint4` per lane in
  flight became eight (32 registers, and the block bound had to drop from four per SM to two);
  Little's law said 4.8 MB in flight against a ~1.5 µs latency was exactly the measured ~3.3 TB/s,
  and one review priced the fix at −46 µs at Qwen T = 8192. Measured: `dispatch` 91.1 → 88.8 µs,
  inside the ~2 % across-build floor. The other review had ranked the **plan kernels** above the
  gather in that same stage and the measurement supports it — at T = 8192 the gather is ~55 µs of
  the 91 and `hist`/`bases`/`emit` are the rest, and `bases_kernel`'s per-expert walk over the
  block histogram is a load-store-add chain of up to 64 L2 latencies in one block. Reverted, and
  the plan walk became that revision's "Remaining gaps" item 2, and round four applied it.
* **A resident A tile for FC2 at Qwen's `K = 512` — built, gated, bit-identical, and 10–36 %
  SLOWER at every row, which is the most informative thing measured this round.** The previous
  revision's "Remaining gaps" item 1 named this as *the* fix: FC2's ncu pass put
  `sm__pipe_tensor_cycles_active` at 12.7 % with TMA delivering ~43 GB/s per SM, so the item looked
  delivery-bound, and at `K = 512` a row block's whole A tile is eight 64-element atoms — 128 KB —
  and fits shared memory once. The kernel built for it gives a CTA a whole (row block, column
  *group*), keeps A resident across the group's column blocks, streams only B through a **12-stage**
  ring (98 KB of B in flight per SM against the item scheduler's 48 KB of A+B), and computes the
  column-group count **on the device** from the tile count the plan wrote, so decode cannot collapse
  into an eight-CTA grid (`cg` is 1 at prefill, 2 at Qwen T = 128, and all 32 at T = 1, which is the
  item scheduler again). It cut A's L2 traffic ~32x at prefill. Measured in one build, one lease, ten
  CUPTI samples each, FC2 stage µs, item → A-resident: T = 1 12.0 → 12.6, T = 32 **151.7 → 206.0**,
  T = 128 243.3 → 275.0, T = 2048 251.7 → 276.2, T = 8192 621.7 → 698.8.

  **What that says.** The item raster is not a raster, it is a **DRAM/L2 locality schedule**, and the
  README already said so without drawing the conclusion: `item = tile · n_blocks + column_block`
  strided by `gridDim.x` means the 148 CTAs of a wave cover *four or five* experts' `down` matrices
  and stream them nearly sequentially, whereas A-residency necessarily spreads the same instant's
  reads over ~74 concurrent experts. Trading 32x of A's L2 traffic for 15x the number of concurrent
  DRAM streams lost, and lost more at small T where each stream is shorter. It also means the
  **delivery-bound reading was wrong**, and one of its inputs was arithmetically wrong too: at
  Qwen T = 128 the short A-fetch box makes A **8 KB** per item, not 128 KB, so the item moved 72 KB
  and TMA ran at ~16 GB/s per SM — the "192 KB per item" in the previous revision was the
  *full-height* arithmetic applied to a row that never fetches the full height. The stage's real
  binding term was the serialized epilogue latency that `G = 2` then removed for 24–29 %, which is
  the same conclusion round two's two failed experiments pointed at. The kernel is **reverted**,
  not kept unselected, on this package's usual rule; the four-height A ladder it was built on top of
  stays.
* **A second accumulator generation at `L = 8` bought by halving `BN` instead of by grouping the
  segments.** Eight live accumulators of 64 columns are all 512 columns of tensor memory, so F3's
  rule — `2 · (live accumulators) · (accumulator width) ≤ 512` — fails and the epilogue of one tile
  cannot overlap the mainloop of the next. There are two ways to make it hold, and only one of them
  is free. Halving `BN` to 32 is **rejected on arithmetic**: it halves the per-item epilogue but
  doubles the number of items, so the total epilogue work is unchanged while the UMMA instruction
  count doubles (a `tcgen05.mma` is a flat ~17 cycles whatever its N) and the A traffic doubles.
  Halving the *live accumulator count* instead — two groups of four segments, which are the declared
  tree's own two subtrees — changes no traffic and no instruction count at all, and that is what
  `G = 2` does for 24–29 % ("Segment-group generations" above). The `BN = 32` variant was never
  built; the grouping made it moot.
* **A fixed 128-row A-fetch height — rejected, and the measurement that rejected it.** A TMA box
  taller than the tensor does not skip the missing rows: it **zero-fills them into shared memory**,
  and those writes are issued and counted in the mbarrier's transaction expectation whether or not
  anything reads them (`ops/mm/mm_sm100` §2.6 establishes the mechanism on the same machine and
  prices it at 1.57x → 1.00x on `M=1 N=4096 K=4096`). This op is the extreme case: at Qwen's
  T = 128 an expert has four routed rows, so a 128-row box delivered 16 KB per stage for 128 bytes
  of operand — about **3.1 GB of pure zero-fill** across FC1 and FC2 against 1.6 GB of real
  operand. The kernel now carries three A tensor maps (8, 32 and 128 rows) and picks the smallest
  that covers `end - first`, **per tile**. That is ownership, not arithmetic: rows above the height
  are past the expert's end, are never stored, and cannot reach another row's accumulator, because
  a UMMA row reads only its own row. So no prologue zeroing is needed here, and with it the
  release-ordering fix `mm_sm100`'s F1 needed does not arise **for the A tile** (it does arise for
  the TMEM allocation sentinel — "Remaining gaps", the closed items above the ranked list). `ISOEXEC_MOE_SM100_AROWS=full` forces
  the full height and the battery's `afetch` phase compares the two bitwise.
  **It was worth 13 µs, not the ~350 I predicted** (Qwen T = 128: 651 → 636 µs total, 557 → 544 on
  `fc1 + fc2`), so my model of the cost was wrong. The Fable review gives the reason (see its
  section): `mm_sm100` §4.4's 9 TB/s aggregate was fitted where the TMA request stream was the sole
  limiter and OOB rows cost request slots, whereas at T = 128 here every weight byte comes from DRAM
  once, each CTA is DRAM-share-bound at ~54 GB/s, and the TMA engine has request slack that absorbs
  the OOB rows — my own pre-fix data says so directly, since FC1 moved 768 KB of TMA bytes per item
  in under 9 µs, i.e. over 85 GB/s per SM *including* the fill. It stays in because it is free and
  correct; what actually dominates `fc1 + fc2` at that row is FC2's serialized epilogue
  (round two's reading, and `G = 2` then removed 24-29 % of it), not the padded UMMA M I blamed
  here first.
* **One `tcgen05.wait::ld` per accumulator in the FC2 merge.** `mm_sm100`'s F2 is the same bug in
  the same place: the wait is a full scoreboard drain, so one per accumulator serialises the
  on-chip merge `L` ways. This package already issues every `tcgen05.ld` of a chunk, across all
  `L` accumulators, before a single wait.
* **`cta_group::2` pairs.** Splitting M needs 256 rows per pair and the served geometries give an
  expert 64–512 rows, so at `T ≤ 2048` half of every pair tile would be padding —
  `ops/mm/mm_sm100`'s F4 measures exactly that cost on a dense GEMM ("at `M ≤ 64` every pair
  configuration burns an SM"). The N-split-with-A-multicast variant is **rejected on inherited
  evidence, not deferred**: TileFoundry's 46 measured rounds have `TG_MCAST` at +69 % on one row
  and +0.5–1 % on another even at `nvjet`'s own 2×2 shape, because a cross-pair multicast turns the
  stage-empty barrier into a whole-cluster barrier and locksteps the pairs every stage.
  **The round-three review corrects this entry, and it is right:** TileFoundry's +69 % row was a
  cross-pair multicast on a 2×2 cluster, where the stage-empty barrier spans *two pairs*. The
  **intra-pair operand split** — each CTA loading its own A and half of B, the pair MMA reading both
  halves — is a different mechanism, is what every 2SM CUTLASS and nvjet kernel uses at 85–90 % of
  peak, and costs one pair's TMA jitter per stage rather than a cluster rendezvous. Conflating the
  two is what this entry did. A pair therefore remains genuinely open for the `T = 8192` rows, where
  an expert has 256 or 512 rows; "Remaining gaps" item 5 carries it with the measurement that would
  decide it.
* **A shared-memory transpose (or `stmatrix`) before the epilogue's global store.**
  `tcgen05.ld.32dp32b` already hands each lane a contiguous run of its own output row, so staging
  moves the same 16 bytes per thread twice instead of once; TileFoundry rejected `stmatrix`
  staging on exactly that arithmetic, and rejected the whole-tile TMEM read (`TG_EPI 3`) against
  the per-subtile one this package uses.
* **A narrow column tile as a general lever.** TileFoundry's mechanism is that a `tcgen05.mma`
  costs a flat ~17 SM cycles regardless of instruction size, so every decomposition that buys
  parallelism by shrinking the UMMA loses more in the mainloop than it gains in the fill. That is
  why `BN = 32` is admitted only while `rows ≤ 8·E` — where the alternative is idle SMs — and never
  at prefill.
* **A partial-sum workspace for the FC2 segments.** TileFoundry's segmented-GEMM campaign found
  uniform split-K uniformly negative at prefill M (2.1–2.7× on every measured shape) with the
  workspace dominating; `m512_n4096` at eight segments writes and re-reads 134 MB for a 1.9 µs
  saving. This package writes no workspace at all: the segment tree lives in tensor memory.
* **A warp reduction over the hidden axis inside `route_score`.** Splitting H across lanes is a
  different reduction order, so it is not a scheduling choice at all.
* **A 4×64 `route_score` slab with one output per thread and shared operands** — built to give
  decode more blocks than the 128×128 tile, and **measured worse**: 149 µs against the thread
  kernel's 63 µs at Qwen T = 128 (two shared loads per FMA, and the tile the slab replaced was not
  the bottleneck the coalescing fix already removed). Removed rather than kept unselected.
* **An 8×8-outputs-per-thread `route_score` tile — built, measured, and it lost, although the pipe
  arithmetic says it should win.** A 16-byte shared read moves 512 bytes for a warp whatever the
  lanes ask for, so one group of four hidden elements costs `4·(TM+TN)` SM cycles of the 128 B/clk
  shared pipe against `TM·TN` cycles of FFMA, and the arithmetic only wins the pipe when
  `TM·TN ≥ 4·(TM+TN)`: 4×4 is 16 against 32 (**LSU-bound by 2x**, so its ceiling is half the FFMA
  rate — measured 38 % at Qwen's 8192-token prefill, which is that ceiling minus barriers and tails),
  while 8×8 is 64 against 64 and 94 % of its instruction stream is FFMA. A 64×64 tile of 64 threads
  at 8×8 measured **186 µs flat against the 4×4's 76 µs** at every row below Qwen prefill and 308
  against 318 there — a wash exactly where it was meant to win, because four times the serial chain
  per thread and a quarter of the threads means the grid never supplies enough warps to cover the
  shared-read latency the bigger register tile buys. This also **corrects the first schedule
  review's LDS.128 arithmetic**: broadcasting across lanes makes a read one bank *wavefront*, which
  is what its bank-conflict correction was about, but it does not make the pipe return 32 lanes'
  16-byte results in fewer than four cycles. The pipe cost is per lane, not per unique address.
* **`__fdividef` or `libdevice.div_rn` in the router softmax.** The recipe's divide is the IEEE
  one, and `div_rn` flushes subnormals — which a massive-activation router row produces
  routinely. (`__fdividef` *is* the declared divide inside the FC1 SiLU, which is a different
  site with a different declaration.)
* **`__expf` / `ex2.approx` for the softmax exponential.** It diverges from ATen's `exp`.
* **Quadratic in-block rank counting** (for each route, count the earlier routes with the same
  expert). Correct, and O(routes²/threads). Replaced by one ordered warp pass that uses
  `__match_any_sync` to *count* lower lanes — warp aggregation for counting, never an atomic's
  return used as a slot.
* **Padding a non-power-of-two top-k to the next power of two.** The zeros re-associate the
  selected-set sum. Refused with a message instead.

## Remaining gaps

**Round five's re-ranking (read this first).**

1. **FC2 at thin experts, Qwen EP1 T <= 1024: the three rows above 1.00.** Per-work-item cost, ~155 us
   flat for 8192 items; GEMM-vs-GEMM +47..+50 us. Every cheap lever the reviews ranked has now been
   built and measured: 16 epilogue warps (shipped), `STAGES = 9` (null), `kChunk = 16` (mixed),
   `G = 4` at `BN = 128` (-4 to -6 %, below its 5 % bar). What remains is the instrumented
   `clock64` build on warp 1 (waits on `acc_empty` versus `full` versus issue), which decides between a
   role-split epilogue (1d) and a 32-row plan (1f); it is now also possible with Nsight Compute.
2. **An item-count floor for the `BN = 128` rule.** It regresses GLM EP8 T = 2048 (+15.7 % FC2) and
   T = 4096 (+7.6 %), breaching the acceptance rule for GLM EP8 T = 2048 (+3.5 % whole forward over
   round 5's earlier digest). The rows it wins have >= ~620 work items and the rows it loses ~240-370,
   so `tile_bound(rows, E) * (H/128) >= 4 * SMs` is the obvious host rule; it needs a new digest, the
   full battery and the matrix again.
3. **`G = 4` at `BN = 128` for GLM:** -18.7 % FC2 at GLM EP1 T = 2048 against the old rule and -15 %
   against `BN = 128` alone (107.5 against 126.7 us), outside its adoption rule (which was written for
   Qwen) but the largest single FC2 number measured this round.
4. **The router at Qwen EP1 T <= 1024** (+4.6 / +6.2 / +15.7 us): the thread/tile ladder is at its
   measured optimum; a prefetch does not help uniformly.
5. **The dispatch plan at EP1** (+8 to +16 us): launch floors; the memset is gone.
6. Item 6 of the previous list (one `acc_empty` arrival per warp) is closed: measured null in round 5
   (`rl/ab-arrive.json`) and now unconditional.

**Five items are closed, and a reader comparing revisions needs to know which of the digest's
changes were races and which were speed.** The first two were correctness hygiene the first Fable
review found; the three after them are round four's work and were items 1's cheap half, 2 and 3 of
the previous list, each with its estimate against what it measured.

* ***closed.*** `tcgen05.alloc` plus the sentinel spin was formally unordered (the same class as
  `ops/mm/mm_sm100`'s F1): the sentinel is a generic-proxy `st.shared` while the allocation result
  reaches the same word through the async (tensor-core) proxy. `csrc/experts.cu` now has
  `fence.proxy.async.shared::cta` after the sentinel store and `tcgen05.fence::before_thread_sync`
  after cute's `allocate()` — which contains no fence of its own — before the `__syncthreads` that
  publishes it. Two instructions, once per CTA, outside every loop.
* ***closed.*** `mechanics_kernel<8,8,1>`'s spill was the `pick[p]` dynamic index: `for p < j` with a
  runtime `j` put `pick[]` in local memory, and the PTX proves it (six `.local` declarations in the
  old build, zero in the new). It is now a **per-lane 32-bit exclusion mask** — a lane owns experts
  `e = lane + 32m`, so "already picked" is bit `m = e >> 5` of one word, the same exact integer test
  with no array and no O(K) rescan per element — plus an explicit `#pragma unroll` on the K loop so
  `best[j]`/`pick[j]` are register writes at compile-time indices. Above `E = 1024` a lane's `m`
  exceeds 32 and the original compare runs, which now costs nothing because it is unrolled.
  **A second, separate cause of the same spill was found and fixed:** `__launch_bounds__(256)` with
  no `minBlocksPerMultiprocessor` makes ptxas aim at eight 256-thread blocks per SM — 65536/2048 =
  **32 registers a thread** — and spill loop-invariant scalars to stay inside it. `(256, 4)` raises
  the budget to 64 and removes it. The same omission was spilling `gather_kernel`.
* ***closed.*** The dispatch plan's three serial chains — the one-warp 1024-route walk, the global
  `canonical_slot` reads and `bases_kernel`'s self-aliasing block walk. Eight sub-chunk warps, the
  shared reads and a sixteen-wide staged walk; `emit` 19.4 → 5.9 µs, `bases` 10.1 → 6.0, the fused
  decode plan 19.9 → 7.3 at Qwen T = 128. The estimate was −8 to −12 µs on the *stage* at T = 128 and
  −20 to −25 at T = 8192; **measured −13.4 and −18.2.** See "Router and dispatch".
* ***closed.*** `route_mechanics`' per-round row re-read. The lane's keys are in registers across the
  K rounds now: 33.0 → 14.1 µs at Qwen T = 8192, 9.7 → 4.7 at T = 128. The estimate was −6 at T = 1
  and −8 to −10 at T = 32 and T = 128; **measured −4.8, −5.7 and −5.1** — right in rank, optimistic
  by about 2x, because the five-level shuffle tree per round is the rest and is not removable without
  changing the declared warp reduction. The one row where it is worth far more than its estimate is
  Qwen's prefill, which the review did not price at all: **−18.9 µs at T = 8192.**
* ***closed.*** `combine` templated on `topk`. The estimate was −15 to −40 µs at prefill; **measured
  −6.4 µs at GLM T = 8192 and nothing at all on Qwen**, because Qwen's `k = 8` already entered the
  four-wide block. The review that priced it at "DRAM-bound, ~67 µs at Qwen T = 8192 against today's
  92" was **wrong about the floor**: 570 MB at the 6.6 TB/s FC1 demonstrates on this machine is
  86 µs, not 67, and the stage measures 92.9 — 93 % of that. There is no instruction-level win left
  in the combine; only fewer bytes would move it, and the bytes are the contract.

The list below is what is left, ranked.

1. **The router at 32768 outputs, which is Qwen T = 128 and the only row more than 1 % behind — and
   it is closed at ~36 µs unless the router stops being its own launch.** That row is +19 µs against
   the baseline and **+14 of it is `route`**: 37.3 µs of `score_thread_kernel` against a 2.0 µs FFMA
   floor. Both obvious levers were built and measured this round and both are worse (`kUnroll = 16`
   null, `blockDim = 128` +11 %; see "Rejected variants"), and the witnessed sweep says the register
   tiles do not fix it either — `t22` is 36.6 against the thread shape's 36.4 while moving **21x
   fewer operand bytes**. Two different shapes with two different structural bounds (~18 µs each,
   one L2 and one LSU) both land at ~36 µs, which is what a problem of 2.0 µs of arithmetic on a
   148-SM machine looks like: latency, not work. **What is actually left is not inside this kernel.**
   The only levers that could matter are (a) fusing the router into whatever produces `x`, which is a
   layer-level decision outside this package, or (b) accepting that the baseline's 27.0 µs is also
   13x its own floor and that the 14 µs gap between them is the price of one ascending fp32 chain
   per output against CUTLASS's blocked SGEMM. Recorded as a gap rather than a plan, because the
   next person should not spend a lease re-discovering the two A/Bs above.
2. **The determinism tax is now the whole of the prefill story, and only the plan and the gather are
   left in it.** At Qwen T = 8192 `dispatch` is 72.4 µs and `combine` 92.8 against the baseline's 9.6
   and 0, while the expert GEMMs are 211 µs *ahead* and the router 10 µs ahead. Both passes are
   contract-mandated in *kind*: "transport is full precision and rounds once" means FC2 writes
   `R × H` **fp32** (1.07 GB at that row against 537 MB in the operand dtype) and the combine reads it
   again, and the compacted `R × H` activation buffer is materialised before FC1 because a grouped
   GEMM wants expert-major rows. What is *not* mandated is that they be separate launches through
   DRAM. **The byte floor is 132 µs against today's 165** (872 MB at 6.6 TB/s), and it decomposes as:
   combine 92.9 against 86 — **93 %, done**; gather 57.1 against 46 — 80 %, and its eight-deep unroll
   was already built and measured null, so what is left there is not Little's law; and the plan's
   15.3 µs, which is four launch floors plus `bases`'s remaining serial walk over 64 blocks. The one
   structural lever untried is still Ampere `cp.async` from a producer warpgroup completing on FC1's
   own `full` barrier with the arrival count raised, which folds the gather into FC1 and is worth the
   write plus the re-read (~70 µs at that row) but not the random-row read itself. Folding the
   combine into FC2's epilogue remains impossible at `k > 2` (it needs token-major ownership; see
   "Rejected variants").
3. **The router's last 2x at Qwen's largest row, and after this round it is one specific kernel, not a
   choice between options.** `t84w` is 260 µs against a 126 µs FFMA floor — 48 % of the machine
   against the baseline SGEMM's 74 %. Eleven shapes and depths were built this round and the ceiling
   did not move, and the round-four review's account of why is the one that survives: at `UNR = 1` a
   group is sixteen shared reads back to back, then their latency, then 256 FFMAs, so the two pipes
   **take turns** and the effective ceiling is `TM·TN/(4(TM+TN)+TM·TN)` — 40 % at 8×4 and 50 % at 8×8,
   which is where every 8×8 shape measured. The fix therefore has to make the shared pipe stop being
   co-critical *and* interleave the stream, and the review ranks one kernel first: a **bf16 shared
   stage fed by `cp.async`, read as `LDS.128` = 8 hidden elements with the upconvert in the inner
   loop**, no register staging at all, a four-deep ring, `CH` back to 32, and an interleaved group loop
   with fragment double-buffering. Its arithmetic: 16 LDS + 128 converts + 512 FFMA = 656 issue slots
   per 512 FFMA at 8×8, so a 78 % issue cap, but the shared pipe falls to 50 % load and the burst
   penalty goes with it; ~220 registers double-buffered, 12.8 KB a stage, 51 KB for four. Estimated
   **~215 µs at 8×8 and ~240 at 8×4 at Qwen T = 8192, and ~65–72 µs on the 524288 rows** (its
   estimates, and its first two estimates this round were wrong by more than their own size). The
   alternative — a separate exact bf16→fp32 pre-pass plus a `cp.async` fp32 stage, which is literally
   what CUTLASS does and keeps the 94 % cap — costs ~21 µs of HBM traffic and a 67 MB scratch, and the
   review puts the two inside its own error bar of each other. **The prerequisite for either is a
   `clock64` instrumentation build**, because ncu is unavailable and nothing else measures the
   load-to-use latency or shows the two pipes taking turns; that build is cheap, is not a speedup, and
   should come first. Also pending and already measured once: `t84u`'s two-h-groups-in-flight at 8×4,
   which is −5 % at 524288 and belongs with the interleaved loop rather than on its own.
4. **FC2's next term after sixteen warps.** At Qwen T = 128 FC2 is now 152 µs moving the 537 MB
   `down` tensor once — 3.5 TB/s, still well under the 6.6 TB/s FC1 demonstrates on the same
   machine — so the chain is shorter but not gone. The reviews' two continuations: if the remaining
   chain is *issue*-bound on the quarter's SMSP rather than latency-bound (the discriminator is
   whether 8 → 16 warps gave less than 10 %; it gave 12–13 %, so it is still latency), the next lever
   is fewer instructions per element — `kChunk = 16` so each `wait::ld` drain covers twice the
   columns, or packing the four `rounded<T>` conversions as `cvt.rn.bf16x2.f32` pairs. And **`G = 4`
   at `BN = 128`** (two accumulators of 128 columns is 512, so two generations still fit) halves
   `n_blocks` and A's L2 re-reads per tile at prefill; its two carried partials are 64 floats a
   thread, which needs the sixteen-warp epilogue to fit, which now exists. Estimated −60 to −100 at
   Qwen T = 8192, with wide error bars.
5. **FC1 at prefill: the `cta_group::2` pair with the intra-pair operand split.** Qwen's FC1 is at
   ~80 % of the DRAM roof at T = 32 and T = 128 and there is nothing there. GLM T = 8192 is the one
   row with a real FC1 question: 805 MB from DRAM in 334 µs is 2.4 TB/s, but four row blocks read
   each expert's weight block, so L2→SMEM is ~4.8 GB in 334 µs ≈ **14.4 TB/s, 97 GB/s per SM**, with
   the tensor pipe at ~54 %. It is co-limited, so halving B's L2 traffic caps the win at ~334 → ~200
   µs on a row this package already wins by 250 — which is why it is ranked fifth and not first. The
   pair is the only lever that reduces bytes per row (each CTA loads its own A and half of B; the
   pair MMA reads both halves), `BN = 256` is not (one generation of 512 TMEM columns, losing the
   overlap that bought 26.9 → 42.2 %), and the raster is not (DRAM is at 2.5 TB/s and is not the
   problem). Gate it on average rows per expert ≥ 256, which both models' `T = 8192` rows satisfy.
   The discriminator before building: `lts__throughput.avg.pct_of_peak_sustained_elapsed` on FC1 at
   GLM T = 8192 — ≥ 80 % says L2-throughput-bound and the pair's −33 % of bytes converts almost
   directly; ~50 % says latency-bound behind a four-stage ring, where it helps less.
6. **The epilogue's arrival count.** All 256 — now 512 — epilogue threads arrive individually on
   `acc_empty`, at the end of a chain the UMMA issuer is waiting on. One arrival per warp behind a
   `__syncwarp`, with the init count at `kEpiWarps`, is the pattern CUTLASS's UMMA consumer pipelines
   use. Priced at 2–5 % of the stage and not applied. (The standing rule beside it: `umma_arrive` is
   executed by all 32 lanes of warp 1 against count-1 barriers and is correct only because
   `tcgen05.commit` is warp-collective with a single arrival — never elect a subset of lanes for it.)
7. **The padded UMMA M, and why `cta_group::1`'s M = 64 is *not* the answer.** 256 experts of width
   512 give an expert one to four routed rows against a 128-row instruction. This round established
   the mechanics: `tcgen05.mma` accepts `m_dim_ = 4` (M = 64) at `cta_group::1`, and CUTLASS's TMEM
   layout for that case (`cute/atom/mma_traits_sm100.hpp`, `tmem_frg` at `N_SM == 1 && M_MMA == 64`)
   is `Shape<Shape<_16,_4>, N>` with stride `Stride<Stride<_1,_32>, _128>` — **16 datapaths in each
   of the four subpartitions** and the **same column count** as M = 128. So it halves the issued
   tensor work, needs no more tensor memory, and changes only the epilogue's row map. It is not
   built, and both reviews agree it should not be: FC1 carries the most padded tensor work at those
   rows and is already at the DRAM roof, FC2's tensor pipe is ~18 % and hidden under the epilogue,
   and the M = 64 layout does **not** spread the epilogue either — a four-row expert still lives
   entirely in quarter 0, readable only by that quarter's warps. Whether the K chain per output
   element is bit-identical between M = 64 and M = 128 also remains an assumption a gate would have
   to prove rather than an argument.
8. **`moe.route_score` is a new score program, not SM90's.** SM90's `deterministic_fp32_gemm` is
   the *installed batch-invariant Triton mm*, whose fold is not this ascending chain. So the two
   architectures' router logits differ, and the mandatory pre-update score gate is a within-arch
   gate on sm100. Closing it means either admitting that Triton kernel on sm100 (its kernels are
   arch-neutral; it is the registry that refuses) or adopting this chain on sm90 — a recipe bump
   on both architectures, which is not a unilateral change. This is the one place this package
   does not reproduce SM90's program.
9. **`moe.shared_expert` is `sm100_eager_v1`**, a torch composition whose two projections go
   through `torch.mm` rather than the `mm` seam. Its rounding schedule matches SM90's `eager`
   epilogue, but its GEMM does not match `mm_trainer`, so it is a separate id. It becomes a
   widening once `ops/mm` declares sm100.
10. **No fp8.** dtir.md §5 wants hardware block scaling at prefill and software scaling at
   decode, with the promotion window equal to the scale group on Blackwell. fp8 tensor cores
   differ between the two architectures, so this would be an architecture-scoped program; none
   of it is built here.
11. **Forward only.** SM90 has a native grouped-GEMM backward (`integration.py::_Experts`);
   nothing here does. `ops.fc1` and `ops.activation` are the two pieces its recompute needs.
12. **Partly wired.** `integration.py` is the shape `ops/moe/resolve.py` asks a package for, so
   **`moe.expert_mlp` resolves on sm100 with no edit outside this package** — the resolver reads
   `IMPL`, `ACT` and `expert_mlp` off the arch-selected package. The other four seams still name
   SM90 impl ids as module constants in `resolve.py` (`SCORE_IMPL`, `COMBINE_IMPL`, `SHARED_IMPL`,
   `MECHANICS`), and keying those on the arch — plus an engine-side `engine_route_mechanics` /
   `engine_combine` / `engine_shared_expert` here — is the wiring pass this package does not do.
   The registry also has **no vocabulary for a cross-arch equivalence class**: a class's membership
   is counted over the arch-selected registry, so `moe.combine.korder_fp32` and
   `moe.route.sorted_topk` carry their sm100 proof in `TWIN_PROOFS` rather than on an
   `ImplSpec.twin_class` field ("What the declarations claim" says why, and names the one gate that
   is red because of it).
13. **No collective transport.** The ETP *relation* is gated (a per-rank subtree fold equals the
   single-rank root) and so is the EP home-rank fold, but both are emulated inside one process.
   There is no symmetric-memory owner combine and no cross-rank tree, which is what SM90's
   `moe_pik_combine_owner.py` provides.
14. **Nemotron could not be measured**: it is not an admitted model in this tree.
   `isoexec/models/` holds Qwen3.5-35B-A3B, Qwen3.5-9B, Qwen3.6-27B (dense), GLM-4.7-Flash and
   MiMo-7B, and only the first and GLM-4.7-Flash are mixtures.
15. **Superseded, and why the ranking keeps moving.** "The fp32 FC2 partials and the dispatch
   gather" were the last item two rounds ago, priced only as traffic; they were item 1 last round;
   they are item 2 now and the combine half of them is **finished** at 93 % of the machine's
   practical roof. The router was "item 3, re-tile it" two rounds ago and is now items 1 and 3, split
   into the one geometry the ladder does not reach and the one register tile that has not been made
   to work. Each round the largest term moves, which is the intended shape of this work: nothing is
   ranked from arithmetic alone any more, only from a measurement on this machine.

## Building

The first call into `_extension.extension()` compiles; nothing is built on import, and the build
needs no GPU. **Compile outside the lease.** `nvcc` needs no device, and a build killed part-way
— which is what a contaminated-lease abort does to it — leaves a stale `lock` file in the build
directory that torch's `FileBaton` is not `flock`-based enough to recover from: every later build
spins on its existence forever. If a build hangs with no `nvcc` running, delete
`<build dir>/lock` and rebuild. (Found by the `rope_sm100` agent; one such lock was cleared out of
this package's cache during bringup, from a digest that is not the current source.)

`_extension.profile_digest()` folds the flag profile, the CUTLASS identity and the source bytes
into one digest — CUTLASS is template code that ends up in the arithmetic, so which checkout
compiled a kernel is part of that kernel's identity and belongs beside its numbers.

```sh
ISOEXEC_MOE_SM100_BUILD_VERBOSE=1 CUDA_VISIBLE_DEVICES= .venv-sm100/bin/python -c \
  "from isoexec.ops.moe.moe_sm100._extension import extension; extension()"
python tools/gpu_lease.py -- .venv-sm100/bin/python -m pytest isoexec/ops/moe/moe_sm100/tests -q
python tools/gpu_lease.py -- .venv-sm100/bin/python isoexec/ops/moe/moe_sm100/tests/moe_relations_gpu.py
```

`ISOEXEC_MOE_SM100_BUILD_DIR` moves the cache; the default is under `TORCH_EXTENSIONS_DIR`,
separated by PyTorch version, Python ABI and source digest.

Seven switches exist **for the battery**, and each selects a SHAPE and never an arithmetic. All seven
are read once per process, which is why the battery drives them through a child process
(`tests/_grid_child.py`, `tests/_score_child.py`) and compares the results bitwise. None of them is
read from Python, so none belongs in `checks/tests/test_numerics_switches_cpu.py`'s table:

| variable | values | what it pins |
|---|---|---|
| `ISOEXEC_MOE_SM100_GRID` | a positive integer | the persistent grid width (how many CTAs do the work) |
| `ISOEXEC_MOE_SM100_AROWS` | `full` | the A-fetch TMA box height, forcing the full 128 rows |
| `ISOEXEC_MOE_SM100_SCORE` | `thread`, `tile32`, `tile`, `t84w`, `t42`, `t22` | which of the six `route_score` shapes runs |
| `ISOEXEC_MOE_SM100_FC1TILE` | `narrow`, `wide` | FC1's column tile width (32 or 128) |
| `ISOEXEC_MOE_SM100_FC2GROUPS` | `1`, `2` | how many segment groups FC2's eight-leaf shape runs |
| `ISOEXEC_MOE_SM100_FC2WARPS` | `8`, `16` | how many epilogue warps FC2's eight-leaf shape runs |
| `ISOEXEC_MOE_SM100_FC2BN` | `64`, `128` | FC2's column tile at eight leaves; when unpinned (and groups and warps unpinned) the host rule picks 128 iff `atoms >= 2` |

`sweep_score_sm100.py` is the measurement that set the four `T·E` thresholds `score_cuda` selects on;
`run_ncu_moe_sm100.py` collects the Nsight Compute counters the schedule reviews read. Neither is a
timing path for the table — `run_bench_moe_sm100.py` is.

## Development record

Round-6 handoff reported 35 pytest passes and 232 battery checks with no failures at its recorded digest. The older complete RL table passed 25/28 rows; the three Qwen EP1 T=256/512/1024 ratios 1.061/1.055/1.055 moved to 0.975/0.969/0.998 after round-6 changes. Profiling found Qwen EP1 FC2 at 163.1–168.6 µs versus FlashInfer 98.3–100.5 µs, with long-scoreboard and memory stalls; dispatch used three launches costing roughly 3–5 µs each. Proposed router staging, dispatch fusion, and grouped top-k were not attempted or qualified. The PLAN_round5 was a proposal; the README above remains the production contract and complete measured table.

### Retained test contract

The relation battery checks router edge values and batch invariance, stable integer dispatch rank/order, FC1/FC2 tree identities, canonical combine order, EP2/EP4 versus single rank, graph replay, alternate tile/grid ownership, subnormal survival, and FP64 accuracy. Its accuracy gate is output-scale based; bitwise gates carry the determinism claim.

### Source cleanup status

Development-only tuning, profile, probe and environment overrides were removed from retained source while preserving the recorded default launch rules. The GPU correctness and timing results above belong to the earlier source digest. This cleanup has CPU syntax/build-source checks only; it is not a new GPU validation or a fresh performance measurement.
