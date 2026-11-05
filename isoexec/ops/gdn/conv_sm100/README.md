> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# conv_sm100: deterministic GDN short conv (width 4) on SM100 (B200)

**Status (2026-10-01): round 4 stopped by usage budget. Backward is at or below `cc1d_fast_det` at 2 of 8 RL cells (target was 8 of 8). Current state, results, ncu findings, ranked suspects, rejected variants and commands: this README.**

Hand-written CUDA (PTX) kernels for `conv.short` on Blackwell: decode window update, packed varlen
prefill with carried conv state, trainer forward, and a fused VJP. No Triton, no CUTLASS/tcgen05 --
this op has no matrix multiply in its numerical graph, so there is nothing for Blackwell's tensor
core generation to change (see "sm100 bits vs sm90 bits" below). Lazy build under
`TORCH_EXTENSIONS_DIR/isoexec/conv-sm100` (override `ISOEXEC_CONV_SM100_BUILD_DIR`), `sm_100a`,
`--fmad=false --ftz=false`.

```python
from isoexec.ops.gdn import conv_sm100 as C
y = C.update(x_ND, conv_state, w, cache_indices=idx, out=x_ND)                       # engine decode (in place)
y = C.varlen(x_TD, w, cu_seqlens=cu, conv_state=st, cache_indices=idx, has_initial_state=has)  # prefill
y = C.conv(x_TD, w, bias, cu_seqlens=cu)                                              # trainer, autograd
y = C.varlen(x_TD, w, cu_seqlens=cu, recipe=2)          # OPTION: recipe v2, declared separately
```

## The RL matrix

This is the table the deployment is judged on, and it replaces round 2's
{2048, 8192, 32768} x {1, 32, 256} axes with the production ones.

**The geometry, and why there are exactly two.** The GDN short conv runs on
`2 * key_dim + value_dim` channels, and `nn/gdn.py::shard` col-shards `conv_w` in three segments by
q/k/v head count, so D **is** TP-dependent. Qwen3.5 declares 16 key heads x 128 and 32 value heads x
128 (`linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads`,
`linear_value_head_dim`), identically in the 9B and the 35B-A3B, i.e. D = 2*2048 + 4096 = **8192 at
TP1**. At the deployed TPs -- vLLM rollout TP8 and Megatron training TP4, from
`examples/production/run_verl_qwen35_dapo.py` as of `e789fd0e` -- that is **D = 1024** and **D = 2048**, which are
exactly the two geometries this package has always benchmarked. GLM-4.7-Flash and MiMo-7B have no
linear-attention rows and therefore no short conv at all, so there is no third geometry to add.

Rows are the RL axis directly: **decode at 256, 512, 1024 and 2048 rows per step** (round 2 stopped
at 256) and **prefill/training at 4096, 8192, 16384 and 32768 tokens** (round 2 measured 2048, 8192
and 32768, so 4096 and 16384 are new -- and 16384 is where the backward plan turned out to be wrong).

**Baselines**, all built from upstream source against this repo's pinned torch for `sm_100a` and
loaded by path into the same interpreter (["Baseline build"](#baseline-build)): `cc1d_fast` is Tri
Dao's `causal_conv1d` under its own `setup.py` flags including `--use_fast_math`, i.e. **what the
shipped wheel is**; `cc1d_strict` is the identical sources under `--ftz=false --fmad=false`, i.e. the
profile this op's numerical program requires; `_cl` is the channel-last layout our caller actually
presents and `_cf` is upstream's channel-first fast path on a transposed contiguous copy it does not
have; `_det` is upstream's deterministic workspace-and-fold backward and `_atomic` its default
`atomicAdd` one, which is not deterministic and which this op may not use. `vllm_triton` is the
Triton pair vLLM actually dispatches for Qwen3.5 GDN on B200. `ours_fastmath` is **this package's own
sources under `--use_fast_math`**: never dispatched, present only so "plan" and "numerics" can be
separated instead of argued about.

### Results (round 4)

One process, one device per block of the run, every provider of a cell in one interleaved rotation
(reversed every other cell), ten CUPTI samples after five untimed warmups, median, summing every
kernel an iteration launches. Conv RL matrix: **`GPU-51c31609-c1ae-1fa6-14b9-da2a172ffd67`** (B200),
`contaminated: false`, **30-31 C**, SM **1965 MHz in all 24 cells**, no throttle bit, witness
(fixed-shape drift check) moved by more than 3% in **0 of 24** cells. The batteries ran on
`GPU-feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc` (clean lease). `before` is the round-3 build compiled from
a snapshot of its sources under another extension name and timed in the same rotation (its backward at
round 3's tile rule with ATen's `part.sum(0)`, which writes fp32 and leaves the slice and cast to later
kernels that column does not charge -- it flatters `before`). `ours_fastmath` is this round's sources
under `--use_fast_math` (diagnostic, never dispatched).

#### Decode (`ops.update`, one token per row; code unchanged this round)
| D | n | ours | ours_v2 | cc1d_fast | cc1d_strict | vllm_triton | ours/cc1d_fast | ours/cc1d_strict | ours/vllm_triton |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 256 | 2.93 | 2.94 | 4.78 | 4.96 | 3.66 | **0.612** | **0.590** | **0.799** |
| 1024 | 512 | 3.52 | 3.54 | 6.94 | 7.17 | 5.02 | **0.507** | **0.491** | **0.701** |
| 1024 | 1024 | 4.93 | 4.86 | 11.17 | 11.39 | 8.06 | **0.441** | **0.433** | **0.611** |
| 1024 | 2048 | 7.86 | 7.86 | 19.76 | 19.92 | 13.76 | **0.398** | **0.394** | **0.571** |
| 2048 | 256 | 3.44 | 3.55 | 7.10 | 7.09 | 5.02 | **0.484** | **0.485** | **0.685** |
| 2048 | 512 | 4.78 | 4.77 | 11.34 | 11.34 | 8.14 | **0.422** | **0.422** | **0.587** |
| 2048 | 1024 | 7.82 | 7.71 | 19.58 | 19.89 | 13.78 | **0.400** | **0.393** | **0.568** |
| 2048 | 2048 | 12.03 | 12.37 | 36.46 | 36.69 | 24.94 | **0.330** | **0.328** | **0.482** |

#### Prefill forward (`ops.varlen`)
| D | n | before | ours | ours_v2 | ours_fastmath | cc1d_fast_cl | cc1d_strict_cl | cc1d_fast_cf | ours/cc1d_fast_cl | ours/cc1d_strict_cl | ours/cc1d_fast_cf | before/ours |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 4096 | 7.09 | 6.02 | 6.61 | 6.14 | 5.90 | 9.20 | 5.50 | **1.019** | **0.654** | **1.093** | **1.178** |
| 1024 | 8192 | 10.75 | 9.78 | 10.08 | 9.04 | 9.94 | 15.04 | 8.99 | **0.984** | **0.650** | **1.087** | **1.100** |
| 1024 | 16384 | 18.34 | 16.83 | 17.20 | 15.22 | 17.57 | 26.35 | 15.70 | **0.958** | **0.639** | **1.072** | **1.089** |
| 1024 | 32768 | 37.92 | 33.86 | 34.96 | 32.05 | 35.73 | 49.94 | 37.15 | **0.948** | **0.678** | **0.911** | **1.120** |
| 2048 | 4096 | 11.06 | 9.87 | 10.40 | 9.31 | 9.97 | 14.99 | 8.34 | **0.990** | **0.659** | **1.184** | **1.120** |
| 2048 | 8192 | 18.99 | 16.77 | 17.98 | 15.78 | 17.66 | 26.40 | 14.43 | **0.949** | **0.635** | **1.162** | **1.133** |
| 2048 | 16384 | 37.70 | 33.89 | 35.49 | 33.10 | 35.30 | 50.29 | 29.73 | **0.960** | **0.674** | **1.140** | **1.112** |
| 2048 | 32768 | 68.88 | 61.71 | 64.46 | 59.33 | 65.60 | 92.99 | 55.49 | **0.941** | **0.664** | **1.112** | **1.116** |

#### Prefill backward (the VJP: kernel + own fold kernel, `dw` bf16)
| D | n | before | ours | ours_fastmath | cc1d_fast_det | cc1d_strict_det | cc1d_fast_atomic | ours/cc1d_fast_det | ours/cc1d_strict_det | ours/cc1d_fast_atomic | before/ours |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 4096 | 25.47 | 17.31 | 16.94 | 20.99 | 34.35 | 12.85 | **0.825** | **0.504** | **1.347** | **1.471** |
| 1024 | 8192 | 37.12 | 27.04 | 25.89 | 26.34 | 44.93 | 20.80 | **1.027** | **0.602** | **1.300** | **1.373** |
| 1024 | 16384 | 63.17 | 54.26 | 53.86 | 45.77 | 76.50 | 44.06 | **1.185** | **0.709** | **1.231** | **1.164** |
| 1024 | 32768 | 105.42 | 89.71 | 88.35 | 81.65 | 140.00 | 88.53 | **1.099** | **0.641** | **1.013** | **1.175** |
| 2048 | 4096 | 35.30 | 26.70 | 26.67 | 27.70 | 46.49 | 19.65 | **0.964** | **0.574** | **1.359** | **1.322** |
| 2048 | 8192 | 72.03 | 54.13 | 54.90 | 43.42 | 74.38 | 39.47 | **1.246** | **0.728** | **1.371** | **1.331** |
| 2048 | 16384 | 104.29 | 91.63 | 90.78 | 76.96 | 136.24 | 79.10 | **1.191** | **0.673** | **1.158** | **1.138** |
| 2048 | 32768 | 176.18 | 160.14 | 157.66 | 136.10 | 247.97 | 162.19 | **1.177** | **0.646** | **0.987** | **1.100** |

### Reading the three blocks

**Decode: 8 of 8 at or below 0.80** against every baseline, as before (code unchanged; `ours` within
noise of round 3).

**Prefill forward: 8 of 8 at or below `cc1d_strict_cl` (0.635-0.678), and 7 of 8 at or below the shipped
fast-math `cc1d_fast_cl` (0.941-0.990); the eighth (T=4096, D=1024) is 1.019, down from 1.144.** Round
3's reading was "the residual against the shipped wheel is the arithmetic the contract fixes". Round 4
found 10% of the forward's instruction count was still execution: the recipe's per-channel mul/add
graph runs on **packed fp32** (`mul.rn.f32x2` / `add.rn.f32x2`, FMUL2/FADD2) -- two independent IEEE
round-to-nearest operations in one instruction, the same rounding points, no FMA, subnormals kept --
25.1 -> 22.6 SASS instructions per element. Forward bits did not move (below). `ours_fastmath` is now
*faster* than the shipped wheel at 7 of 8 and the gap to it at T=4096 is 1-4%, i.e. the "3-9% of
shared-memory staging" round 3 could not find is mostly gone without staging (which was tried and
rejected, below). Against `cc1d_fast_cf` (a layout our caller does not have) ours is 0.91-1.18.

**Prefill backward: 8 of 8 at or below `cc1d_strict_det` (0.50-0.73) and at or below
`cc1d_fast_det` at 2 of 8 (T=4096 at both D; 0.83 and 0.96); 1.03-1.25 elsewhere.** Round 3's table
was 1.13-1.61 above `cc1d_fast_det` at all 8. The remaining gap is **not** the fold (4-7 us of
58-160 now) and not arithmetic (`ours_fastmath` is within 0-3% of `ours` at T=4096-8192 and 1-6% at
the large shapes -- its win above is `MUFU`/FTZ, which the contract excludes). See "Round 4" for the
counter evidence.

### Round 4: the fold kernel, packed fp32, register cap, and what the counters said

**Backward scope (user decision, round 4).** Backward kernels need not be bitwise deterministic across
plans or batch compositions, but must contain **no atomics** (no float `atomicAdd`/`RED` anywhere). The
backward gate is therefore `_bwd_gate.py`: a SASS scan of the compiled extension (**0 `ATOM*`/`RED*`
among 677,256 instructions**) plus accuracy against float64 autograd and against Tri Dao's strict
deterministic backward. At T in {4096, 16384} x D in {1024, 2048}, bias-free SiLU, bf16, error relative
to max|float64 reference|: `dx` ours 0.0020-0.0034, `cc1d_strict` the same to the digit (0.0020-0.0034,
both are one bf16 output rounding; ours vs strict 0.0008-0.0018); `dw` ours 0.0020-0.0027 (we return the
parameter dtype, one bf16 rounding of the fp32 fold), `cc1d_strict` writes fp32 `dw` (error < 1e-6).
Forward keeps the full contract. The fold nevertheless *is* a fixed-order, atomic-free tree (below),
because that is also the fastest correct shape, and the `dx` and partial-row bit-identity gates stayed
on as regression tests (they cost nothing).

**1. Our own fold kernel replaces `part.sum(0)`.** `csrc/conv_bwd.cu::fold_dwdb`, one pass over the
`[tiles, D, 5]` partial rows, 128-bit loads, casting straight into `dw [D, 4]` (weight dtype) and
`db [D]` (bias dtype) -- no `[D, 5]` fp32 intermediate, no slice, no cast kernels. The tree
(`ops.FOLD_GROUPS = 64`, per (channel, tap|bias) column, every add an fp32 `add.rn`):

    P_g   = ((row_g + row_{g+G}) + row_{g+2G}) + ...     rows g, g+G, g+2G, ... < H ascending
    total = ((P_0 + P_1) + P_2) + ... + P_{min(H,G)-1}   groups that own a row, ascending

with `H` the tile count. A bare ascending chain (G = 1) was measured and is not viable: 5*D chains
cannot cover a DRAM round trip (fold alone, D=1024, H=1024: G=1 54.9 us, G=4 16.7, G=8 10.2, G=16 6.9,
G=32 5.5, G=64 5.3; ATen 9.1). In situ -- (kernel + fold) minus kernel, the number that matters, because
the fold reads partial rows the kernel has just evicted -- ATen costs 10.5-22.4 us at the RL shapes and
this fold 4-13 us (G=64, 8 channels per block, 4 rows in flight per thread; 14 execution variants
swept, all bit-identical, `test_fold_kernel_is_the_declared_tree`). Under Nsight Compute the fold is
latency-bound (long-scoreboard 74-82%, DRAM 21-48% of peak, 15-26% warps active): a standalone
second kernel cannot do better than a cold 20-56 MB read; fusing it into the VJP kernel with a
last-block-done ticket would remove the launch and L2-hit the rows, and was **designed but not built**
(its tree would be chunked rather than interleaved, ~4 us of tail would stay exposed; at most 4-8 us
of 58-160).

`dw`/`db` bits moved at every shape against round 3 (new tree, new tile count): `_bwd_bit_identity.py`
(previous build's `.so` beside this one, 480 comparisons): **`dx` 480/480 bit-identical, the partial
rows 480/480 bit-identical, `dw`/`db` == the declared tree of those partial rows 480/480**, and differ
from ATen's `part.sum(0)` in 432/480 each (the declared move).

**2. The token-tile rule no longer dodges ATen.** `bwd_plan` is `12 / 18 / 20` tokens for
`T <= 8192 / <= 16384 / above` (the full table, tiles 10-40 with the final kernel, is in its
docstring); the round-3 band logic (`FOLD_BAD_H`) is deleted. Every tile in 12-24 is within ~4% of the
best and a long tile loses: tile 32 costs 8-22% at T <= 16384.

**3. Packed fp32 (`.f32x2`) in the interior walk: 53.6 -> 38.6 instructions per element, the VJP
went from issue-bound to latency-bound.** Nsight Compute on the round-3 kernel (T=16384, D=1024, tile
16): `issue_active` 79%, DRAM 20% of peak, 36.3M warp-instructions = 69 per element (53.6 interior + 15
of per-tile prologue: three halo `dz`, eight-deep priming, partial store) -- an *issue-bound* kernel,
which is why recipe-neutral instruction cuts were the lever, not memory. With `CPTb == 2` each thread
owns a channel pair, so `BODY2` evaluates `preact`, the `dsilu` polynomial, `dz`, `gx` and the five
accumulators on `mul/add/sub.rn.f32x2` (vec.cuh): lane for lane the same IEEE RN operations in the same
order (`expf`, `__fdividef` stay scalar), `--fmad=false` untouched. SASS interior loop: 857 -> 618
instructions per 8 tokens x 2 channels; `inst_executed` 36.3M -> 27.1M. Registers rose 80 -> 92 (21
resident warps instead of 25) and the time did not move until `__launch_bounds__(BT, 768 / BT)` capped
them back at 80: **-7 to -10% at T >= 16384** (probe, tile at the plan, us, cur / minBlocks 10 / 12 /
14 / 16: T=16384 D=2048 100.4 / 92.3 / 91.7 / 98.5 / 105.4; T=32768 D=2048 177.1 / 158.7 / 159.9 / 174.1
/ 190.6), bit-identical. After both: `issue_active` 67-69%, long-scoreboard 25-30% of stalls, 80 regs,
DRAM 22-37% of peak -- latency-bound at 21-25 resident warps per SM, no longer instruction-bound, so
the two ~4% remaining levers (address arithmetic ~8.5 of 38.6 instructions; the per-tile prologue) were
not pursued.

**4. The forward got the same treatment** (`emit`, recipe v1 only; recipe v2 and decode untouched):
the interior loop at cpt = 4 went from 25.1 to 22.6 instructions per element and the forward moved
5-12% (`before/ours` 1.09-1.18 above). `_fwd_bit_identity.py` (previous build beside this one): **2240
comparisons of every output and carried-state tensor (packs x D x dtype x weight dtype x bias x
activation x state x 7 launch plans, with inf, NaN, -0 and subnormals in the input), 0 differing.**
Recipe v2's battery passes unchanged (8/8) and the v1 battery is 13/13.

**5. Forward at T=4096 with shared-memory halo staging (upstream's design): bit-identical and 1.6-6x
SLOWER; rejected.** Built as `varlen_fwd_staged` (a block stages `TT + 3` rows of a 32 x cpt-channel slab
with 128-bit coalesced loads, every element read from global once, halo included; `TG` token groups walk
`TT / TG` tokens from shared memory; boundary blocks run the unchanged general path). 2016/2016
comparisons bit-identical to the register-window kernel over 14 (cpt, tile, token-groups) configs, ragged
packs, state, hazards. Timing at T=4096, D=1024 (us; plan 6.37): TT=16 10.6, TT=32 13.6-15.2, TT=64
20.9-22.1, TT=128 38-39 -- worse as the tile grows, at every one of the 8 RL cells. Cause (counter-free
but consistent with the sweep): one wave of blocks that all load, barrier and compute in lockstep
cannot overlap memory with arithmetic the way independent register-window warps do; shrinking the tile
to recover overlap converges on the existing kernel. Upstream's win comes from the *same* instruction
count, not from staging; the packed-fp32 change above closed the T=4096 gap (1.144 -> 1.019) instead.
The source is not shipped. 16-byte lanes (cpt = 8, requested by the profiling review) were swept with the
final kernel over the full (tile, threads, cpt) grid at all eight RL cells: **cpt = 4 wins at 8 of 8**
(cpt = 8 holds 100 registers = 20 resident warps).

**Review items.** The profiling review's recipe-neutral item (16-byte loads) is the measurement just
above; its recipe-gated item (`ex2.approx` + `rcp.approx` SiLU) is **not taken**: v1's contract is
libdevice `expf` + `__fdividef`, and recipe v2 (the declared `fma.rn` option) keeps both too -- an
approximate SiLU would be a third declared recipe with its own battery, left to the recipe owner.

**The remaining backward gap, from counters (not argument).** After this round the VJP is 0.50-0.73 of
`cc1d_strict_det` at every cell and 1.03-1.25 of `cc1d_fast_det` at six of eight. `ours_fastmath` is
0-6% ahead of `ours`, so ~5% of it is the contract's `expf`/FTZ; the rest is a kernel that is
latency-bound at 80 registers (long-scoreboard 25-30%) with a cold 4-7 us fold behind it.

### What round 3 changed: the backward's token tile, and the ATen fold behind it (SUPERSEDED by round 4 above: ATen's fold and the band rule are gone)

`bwd_plan` returned `16 if T <= 4096 else 32`, fitted on {2048, 8192, 32768} and interpolated to
everything between. At **T = 16384** -- an RL prefill/training token count that had never been
measured -- it was badly wrong:

| | round 2's plan (tile 32) | round 3's plan (tile 16) | |
|---|---:|---:|---|
| T=16384, D=1024 | 77.94 us | **62.99** | **-19.2%** |
| T=16384, D=2048 | 118.62 us | **104.21** | **-12.1%** |

and that is what moved those two cells from 1.000 and 0.865 of `cc1d_strict_det` to 0.804 and 0.765.
The bit-gated probe at the RL shapes (`_tune_probe --rl`, the timed call being
`varlen_bwd(...).sum(0)` exactly as `_ConvFn.backward` issues it, `GPU-087b0f09`):

| T | D=1024, tile 16 / tile 32 | D=2048, tile 16 / tile 32 |
|---|---|---|
| 4096 | **25.5** / 25.7 | 35.9 / **34.9** |
| 8192 | > 39.4 / **37.4** | > 71.7 / **71.7** |
| 16384 | **63.1** / 76.6 | **105.0** / 118.6 |
| 32768 | 106.1 / **106.1** | 192.5 / **176.4** |

**The cause is not in this package's kernel.** It is `part.sum(0)`, the ATen reduction over the token
tile axis that folds the `[tiles, D, 5]` partial buffer. Timed on its own over `[h, D, 5]` fp32 in the
same lease:

| h (= the tile count) | 128 | 256 | 384 | 512 | 640 | 768 | **1024** | 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `part.sum(0)`, D=1024 (us) | 4.21 | 5.87 | 7.49 | 9.10 | 10.72 | 12.37 | **9.01** | 11.57 |
| D=2048 (us) | 4.30 | 6.00 | 7.71 | 9.36 | 11.01 | 12.67 | **10.61** | 16.77 |

ATen switches to a two-stage reduction somewhere around 1024 rows, so **the cost per partial row is
about 2.6x worse at h = 512-768 than at h = 1024**. The tile count *is* h, so tile 32 puts T=16384 at
h=512 (the bad band) while tile 16 puts it at h=1024 (out of it) -- and symmetrically tile 16 puts
T=8192 at h=512, which is exactly the configuration that loses there. That is the whole pattern in
the probe table. `bwd_plan` is therefore written as "avoid the band" (`FOLD_BAD_H = (384, 896)`,
prefer the larger tile otherwise because a shorter buffer is less traffic) rather than as four
hardcoded T buckets; it reproduces the measured optimum or a tie within 3% at all eight RL cells.

**This moves `dw`/`db` bits at T in (8192, 16384], and that is declared rather than discovered.**
Backward carries a fixed *per-plan* fold tree plus the float64 gate, never a cross-plan bitwise
contract, and the tile count is the height of `part.sum(0)`. `dx` carries no such freedom and did not
move: `_bwd_bit_identity.py` re-run this round reports **`dx` 480/480, `dw` 480/480, `db` 480/480
bit-identical** between two builds of the current sources, and the cross-plan half of the same script
shows `dx` bitwise equal at all five packs under a deliberately different tile while `dw`/`db` differ
in ~1500-3500 of 4096 elements with a max relative delta of 7.2e-5 to 1.4e-3 -- which is the freedom,
stated as a measurement. Anyone holding golden `dw`/`db` from round 2 at 8192 < T <= 16384 sees a
change; every forward tensor, every decode tensor, every conv state and every `dx` is untouched
(the csrc did not change at all this round, so the 6276-tensor forward/decode bit set is unchanged by
construction).

Writing the fold as a kernel of this package's own would remove the non-monotonicity outright -- 21 MB
at h=1024, D=1024 is ~4 us of streaming against ATen's 9.0 -- and is **still not done**; it would move
`dw`/`db` at every shape, which is a bigger decision than a plan constant. It is the largest single
item left on the backward.

### What round 3 measured and did NOT change

- **The forward plan is within 2% of the per-shape best at all eight RL cells.** The full
  `(tile, threads, cpt)` sweep at the RL shapes: the rule is the measured best at 5 of 8 and 1.4-2.1%
  off at the other 3 (T=4096 D=2048 wants (8,256,4), T=8192 D=2048 wants (16,256,4)). There is no
  15% of tile/block/vector-width slack behind the forward's gap to `cc1d_fast_cl`; the `ours_fastmath`
  control says the same thing from the other side.
- **The decode plan is the measured best or within 1.5% at all eight RL cells**, including the four
  new row counts: `decode_plan`'s `(32, 8)` above N=64 is the best config at 6 of 8 and 0.3-1.4% off
  at the two where `(128, 8)` wins. Unchanged.
- **`bwd_plan`'s block width and channels-per-thread (64, 2) are unchanged**: 128 threads is
  0.2-1.2% better at four of the eight cells and worse at the rest, which is inside the spread.

## Numerical contract (arithmetic version 1) -- identical to conv_sm90

Per (token, channel), identical in every kernel, so decode == chunked prefill (any split point,
including chunks shorter than the window) == trainer forward, bit for bit, independent of batch,
pack position and execution plan:

- `h3, h2, h1` = previous three inputs of the same sequence (oldest first), else the carried state, else `+0`.
- Operands widened exactly to fp32; `acc = w0*h3; acc += w1*h2; acc += w2*h1; acc += w3*x0` (mul.rn/add.rn,
  no FMA); `acc += bias`; SiLU `acc / (1 + expf(-acc))` (libdevice `expf`, `__fdividef`, no FTZ); one RNE cast.
- Final conv state = last three inputs verbatim (shifted old window for sequences shorter than 3).
- Sequence bounds are read from `cu_seqlens` inside the kernel: no host sync, CUDA-graph capturable.
- Padding lines (`< 0` or `== null_block_id`) are never read or written.

`csrc/common.cuh` is not a re-derivation of `conv_sm90/csrc/common.cuh`; it is the same file, with
only the namespace and comments changed. See "sm100 bits vs sm90 bits" for why that's the correct
amount of change.

## Arithmetic version 2 -- an option, declared, not the default

`spec.py` declares a **second** impl of the same op: `sm100_conv_fma_v1`, version 2, reached only by
an explicit `recipe=2` on `ops.varlen` / `ops.update`. Its schedule, in full (`csrc/recipe_v2.cuh`):

- identical tap **order** to v1 -- oldest history first, current input last;
- `acc = w0*h3` (`mul.rn`), then `acc = fma(w1, h2, acc)`, `acc = fma(w2, h1, acc)`,
  `acc = fma(w3, x0, acc)` -- three `fma.rn`, so **four roundings per token instead of seven** and
  each product kept at full width inside its own contraction;
- everything else character for character v1's: `acc += bias` as a separate `add.rn`, SiLU still
  libdevice `expf` with `__fdividef`, FTZ still off, one RNE output cast.

Why this is admissible under [docs/dtir.md](../../../../docs/dtir.md) and is not "fast math by the
back door": section 7 says what is numerical about an elementwise op in so many words -- *"Only the
scalar graph is numerical: **fused or separate multiply-add**, packed or scalar, the implementation of
each transcendental, division form, cast points and rounding, constants"*. Fused-or-separate is a
choice the scalar graph **declares**; what the contract forbids is one the **compiler** chooses.
That is exactly what `-fmad=true` would reintroduce -- contraction would then depend on how each
template instantiation happened to be scheduled, so decode, chunked prefill and the trainer could
disagree inside one architecture, which is the failure `--fmad=false` exists to prevent (and the
reason `attention/mla_sm90/DESIGN.md` gives for the flag; section 8 puts it as "the scalar and
tensor-core profile is part of every identity, verified on the final machine code" -- which is why the
`fma.rn` count in v2's SASS is reported above and not just intended). `__fmaf_rn` is an IEEE-754
fusedMultiplyAdd with one specified rounding, as architecture-independent as `__fmul_rn`; writing it
explicitly pins the contraction to the three places named above instead of leaving them to ptxas. So
v2 is a *declared* schedule with its own impl id, its own version and its own battery -- which is
what a rounding-schedule change owes -- and not a silent change to v1. It uses no `--use_fast_math`,
no `__expf`, no FTZ.

**v2 is not bitwise equal to v1 and is never compared to v1's bits.** Its battery
(`tests/test_recipe_v2_gpu.py`, 8 tests, all passing on a leased B200) gates it on: the rounding
schedule itself, *bitwise*, against a float64 oracle (with operands drawn from `[0.5, 2)` every
intermediate of both schedules is exactly representable in float64, so float64 arithmetic with one
`.float()` RNE cast per declared rounding point **is** the declared program -- the same kind of
oracle v1 uses against ATen's fp32 mul/add chain, for the one thing ATen cannot spell); accuracy
against float64 on ragged packs x dtypes x bias x activation; batch, pack-position and
execution-plan invariance (72 combinations); chunked prefill + carried state + decode reproducing
the unsplit v2 forward across three state layouts (42 cases); hazard patterns reproduced identically
by v2's decode and v2's prefill; repeat-launch and CUDA-graph bit-equality; and the refusals. On
fp32 operands 44.8% of outputs differ from v1, and v2 is the more accurate of the two against
float64 (3.79e-7 vs 4.85e-7 relative) -- as it must be, rounding three fewer times.

It is measured in "Measured results" below. **The default is unchanged**: `integration.install()`
never selects it, `fwd_plan`/`decode_plan` are v1's, and the trainer's autograd path stays on v1
(the VJP recomputes the pre-activation, so a v2 trainer needs a v2 VJP, which is not written).
Whether v2 should become the default is a recipe decision, not a kernel one, and is left open.

Not bitwise equal to the vendored vLLM Triton pair (bf16 products, `tl.exp` approx, `div.full`, FMA).
Engine and trainer switch together: `integration.install()`, reached from
`ops/_dispatch.install_arch_impls` on the arch whose `FAMILIES["conv"]` row names this package
(already wired centrally; this package only had to exist and pass its battery).

Backward: one fused reverse walk per token tile (recomputed pre-activation, SiLU derivative, dx,
dw/db partials), one execution layout (`ops.bwd_plan` picks its token tile, block width and channels
per thread). No bitwise contract against an external oracle; validated against float64 autograd. The
**weight-gradient reduction order is fixed and documented**: within one launch, `varlen_bwd` walks
every token tile from its last token to its first (newest to oldest) accumulating `g0..g3, gb` in
per-tile fp32 registers, tiles write one `[tiles, D, 5]` partial buffer, and `ops.py`'s
`_ConvFn.backward` folds it with `part.sum(0)` -- one fp32 reduction over the tile axis, independent of
how many other sequences share the launch. (Precisely: `sum(0)` is ATen's own reduction tree for that
shape, which is deterministic for a given shape and torch build but is *not* a left-to-right
ascending sum; an earlier revision of this file described it as sequential, which was wrong. What the
contract actually promises, and what the test checks, is that the tree is fixed for a fixed plan.) Two consequences: (1) repeated launches of
the same pack are bitwise deterministic (`test_backward_weight_gradient_tree_is_fixed`); (2) the fold
tree is not claimed invariant to *tile count* (a different plan changes how many partial rows
`.sum(0)` adds, and floating-point sums are not associative) -- exactly like conv_sm90, backward
carries no cross-plan bitwise contract, only a fixed per-plan tree and a float64-accuracy gate.

## sm100 bits vs sm90 bits

**They are equal, by construction, and the argument does not need a Hopper GPU to make**: every
operation in `common.cuh`'s scalar graph -- `__fmul_rn`, `__fadd_rn`, `expf`, `__fdividef`,
`__float2bfloat16_rn` -- is a **libdevice software routine or an IEEE-754 rounding mode**, not a
hardware tensor-core instruction. Unlike a GEMM (wgmma's k-step is 16, tcgen05's is 32, so the fp32
accumulation order over K literally differs between the two architectures), this op issues no
`wgmma`/`mma`/`tcgen05` instruction anywhere: it is a plain per-channel scalar kernel run by ordinary
CUDA threads, and nvcc's `--fmad=false` profile is shared verbatim between the two architectures
(`build_cache.NUMERICS_FLAGS`). There is no compute-capability-conditioned code path in
`csrc/common.cuh`, `conv_fwd.cu` or `conv_bwd.cu` -- the kernel bodies compiled for `sm_100a` are
textually the sm90 kernel bodies with the namespace renamed.

What is **not** verified by a direct on-device bitwise diff: this bringup environment's 7 leased GPUs
are all B200s (`docs/sm100-bringup.md` section 3); no H100 is reachable from here to run
conv_sm90's compiled cubin side by side (and an `sm_90a` cubin does not load on an `sm_100a` device --
the `a` variants are not forward compatible, so this could not be done even by copying the binary
over). The evidence this package offers instead is transitive: `test_accuracy_vs_float64_and_eager_recipe`
proves the **linear (no-activation) path is bitwise equal to ATen's own separate-launch fp32 mul/add
chain** -- an architecture-independent oracle that has nothing to do with either package's CUDA
source -- and conv_sm90's battery makes the identical claim against the identical oracle. Two
programs bitwise equal to the same third program are bitwise equal to each other. The SiLU path adds
`expf`/`__fdividef`, which are libdevice bitcode (not hardware instructions) linked identically by
nvcc on both architectures; this is architecturally the same guarantee, stated instead of measured
here because there is no float64/ATen oracle for a transcendental to key off. Should a doubt ever need
resolving on real hardware, the reproduction path is: build this package's `conv_fwd.cu` unmodified
except for `-gencode=arch=compute_90a,code=sm_90a` and diff against `conv_sm90`'s own binary on an
H100 -- they are the same source modulo the namespace, so this would be checking the toolchain, not
the recipe.

## Design choices with measurements

Blackwell's 148 SMs and its HBM3e memory system change the *occupancy and data movement* this
MMA-free kernel needs, not the arithmetic. The forward and decode plans below were rebuilt in the
previous pass and are unchanged; this pass rebuilt the **backward** around the latency diagnosis that
pass ended on, and added recipe v2 as a declared option. `csrc/conv_fwd.cu` and `csrc/conv_bwd.cu`
carry the per-kernel rationale in their headers, and this section carries the numbers. Every number
here was taken on `GPU-087b0f09` (B200) under `tools/gpu_lease.py`.

### The measurement that frames everything else

Tri Dao's `causal_conv1d` -- the production CUDA kernel this package is asked to match -- ships
compiled with `--use_fast_math`. That turns `expf` and `/` into hardware `MUFU` approximations,
contracts every multiply-add into `FFMA`, and flushes subnormals. This op's numerical program forbids
all three: taps accumulate through separate `__fmul_rn`/`__fadd_rn`, SiLU uses libdevice `expf` and
`__fdividef`, and the build profile is `--ftz=false --fmad=false`. So the *same upstream source* was
built twice (see "Baseline build") and both were disassembled, and this package's own kernel was built
a third time under `--use_fast_math` purely as a control:

| forward, channel-last, bf16, width 4 | SASS instructions per element |
|---|---|
| Tri Dao's kernel, upstream `--use_fast_math` profile (`cc1d_fast`) | 25.0 |
| **this package, mandated profile** (interior loop; `cpt` 8 / 4) | **25.1 / 26.6** |
| this package, **recipe v2** (`cpt` 4): three `add.rn` + three `mul.rn` become three `fma.rn` | **23.5** |
| this package *before* the previous pass, mandated profile | 40.5 |
| Tri Dao's kernel, mandated `--ftz=false --fmad=false` profile (`cc1d_strict`) | 57.2 |

(Counted the same way in both passes: the interior loop of the `bf16/bf16, 128 threads, cpt 4,
SiLU, no bias, no state` instantiation in `cuobjdump --dump-sass`, divided by the 16 elements one
trip retires. v2's saving is exactly the predicted three instructions per element -- 48 `FMUL` and
48 `FADD` out of the loop, 48 `FFMA` in -- and it costs **no** registers: 48 either way.)

Of this package's 25.1, **14 are the mandated SiLU** (measured directly: the same kernel with
`activation=None` is 11.0) and 7 are the four `mul.rn` + three `add.rn` the recipe spells out, leaving
~4 for bf16 conversion, addressing and loop overhead. `cc1d_strict` is the highest of the four because
upstream writes SiLU with the `/` operator, which without fast math becomes an IEEE-correct division
(`FCHK` plus a Newton sequence) where this package's recipe says `__fdividef`. Registers, which is the
other half of the story: 48 for upstream's kernel, 64 for this one at `cpt = 4`, ~100 at `cpt = 8`.

Backward tells a different story, and the control build is what shows it: the upstream channel-last
VJP with SiLU is 35.5 instructions per element under its own profile and 71.6 under ours, a 2.02x
numerics penalty -- but **this package's own VJP is the same speed with and without fast math**
(`ours_fastmath` in the tables below is within 1% of `ours` at five of six shapes). The backward is
latency bound, not issue bound, so its remaining gap is plan, not numerics.

### Forward

`varlen_fwd` was rebuilt around four facts.

1. **The old prologue, not the halo, was what capped the tile.** Thread 0 binary searched `cu`, then
   *serially* filled `hist/flags/seqof[tile+2]` in shared memory while the other 127 lanes waited on
   a `__syncthreads()`. That is O(tile) serial work per block, so growing the tile grew the prologue
   as fast as it shrank the halo -- which is exactly why the previous tuning pass found `(8, 128)`
   winning at every size and concluded Blackwell "wants smaller tiles". It wanted a smaller prologue.
   The table is gone: each thread now keeps a three-register sequence cursor (`s, start, end`) and
   advances it along its own token loop. Redundant across the block, but branch-uniform, L1-resident
   and barrier-free. The kernel uses no shared memory at all.
2. **With the table gone the tile is a runtime argument**, so `fwd_plan` picks any tile instead of
   snapping to one of four compiled constants.
3. **The window shift was free to delete.** `h3=h2; h2=h1; h1=cur` is 3 `MOV`s per element. The token
   loop is now unrolled by four over a four-deep rotating register bank: at step `i` the taps are
   banks `(i, i+1, i+2, i+3) mod 4` and the load target is bank `(i+3) mod 4`, all compile-time
   indices. Zero moves. With the bf16 widen done on the 32-bit words of the load rather than on its
   16-bit members (`vec.cuh`'s `widen_vec`: `lo = w << 16`, `hi = w & 0xffff0000`, exact by
   construction for every bit pattern), that took the interior loop from 40.5 to 25.1 instructions
   per element.
4. **Then occupancy was what was left, so the per-thread channel width became a knob.** Registers
   scale with it -- the four-deep window, the four taps and the bias are all per-channel arrays -- and
   at the 8 channels this package had always used, ptxas needs ~100 registers, i.e. 20 resident warps
   against upstream's 40. At `cpt = 4` it needs **64**, so 32 warps, for 6% more instructions per
   element. That trade wins at **every** shape measured, by 4% to 25%.

An interior fast path (whole tile plus its three-token halo inside one sequence) skips metadata, state
access and spill accounting entirely -- the common tile in a Qwen3.5 prefill.

5. **What was left after that is the arithmetic the contract fixes, so this pass made the contract a
   choice instead of guessing at it.** `RECIPE` is now a template parameter of both forward kernels
   (`varlen_fwd` and `update_fwd`): `1` is `common.cuh`'s graph, reached through the identical call
   so the default path's generated code cannot drift, and `2` is `recipe_v2.cuh`'s explicit
   `fma.rn` contraction. v2 is instantiated for four of the six forward launch configs and three of
   the five decode ones (a config outside that set is a refusal, not a silent fallback to another
   schedule) -- every instantiation is paid for in compile time, and v2's plan rule is v1's.

`fwd_plan` (`_tune_probe.py`, CUPTI median of 10 after 5 warmup, every
`(tile, threads, cpt)` in {4,8,16,32,64} x {64,128,256} x {2,4,8}):

| T | D=1024 best | D=2048 best |
|---|---|---|
| 2048 | (4,128,4) 4.54us | (4,128,4) 6.98us |
| 8192 | (8,128,4) 10.75us | (16,256,4) 18.50us |
| 32768 | (16,128,4) 37.50us | (16,128,4) 69.28us |

`cpt = 4` and 128 threads win or tie everywhere. Tile still trades halo re-read (`3/tile` extra reads,
37.5% at tile 4 and 9.4% at 16) against warps in the grid, and the grid side wins while the working
set fits in L2. The rule in `fwd_plan` reproduces the measured best at five of six shapes and is 1.6%
off at the sixth; `bench_vs_causal_conv1d.py`'s `ours_probe_best` column reports that residual
directly rather than asserting it.

### Backward

This is where the pass spent its effort, and the previous pass had already named the target: the
reverse walk exposed **two serialized DRAM latencies per token** (it loaded `dy[t]` and used it in
the next instruction, then loaded `x[t-4]` at the bottom of the trip for the next iteration, with
the sequence cursor and the `k == 0` reload branch preventing the compiler from hoisting either
across iterations) against ~140 issue cycles of work. The evidence it was latency and not
arithmetic: the VJP ran at 1.71 TB/s against a 6.1 TB/s streaming ceiling and ~40% of its issue
roofline, and its own `--use_fast_math` control was within 1% of it at five of six shapes.

Three things happened, in this order.

**1. An interior fast path, pipelined eight deep.** A tile whose span *plus its three-token halo at
both ends* lies inside one sequence has `k == 3` and `f == 3` at every token, so it needs no
cursor, no masks and no reload branch. That is what makes the walk schedulable, and the schedule is
the forward kernel's idea taken one step further:

* the input window becomes an **eight-slot rotating bank indexed by position, not by token id** --
  the loop is unrolled by eight, position `i` reads slots `i..i+3 (mod 8)`, and every index is a
  compile-time literal, so there are no moves and nothing lands in local memory;
* the load issued **after** position `i` targets the slot that position just freed. What it fetches
  is `x[t-8]`, which is eight tokens of arithmetic away from its first use, so eight `x` loads and
  eight `dy` loads are in flight per thread in steady state instead of one or two;
* `dy` rides the same eight-slot bank *unwidened* (each `dy[t]` is consumed exactly once, so
  widening at use costs nothing and the bank costs half the registers);
* the three carried `dz` values become a four-slot bank on the same scheme, which deletes the
  `d3=d2; d2=d1; d1=dz` shift;
* the guard carries `a >= 8`, which is what lets every prefetch run **unclamped** -- the deepest
  index the path touches is `a - 8`. A tile starting in the pack's first eight tokens takes the
  general path (there is at most one per launch, and it is a boundary tile anyway).

The general path -- sequence boundaries, missing history, short tiles -- is unchanged, character for
character, and so is every arithmetic expression in the fast path. `dx` is therefore bit-identical
to the build this replaces, and was checked that way rather than argued (below).

**2. One `mul.wide` per token instead of three.** `x`, `dy` and `dx` have one shape, so one row
offset serves all three, and the interior walk moves it by a constant stride: ptxas was emitting
three `IMAD.WIDE` per token for `int64_t(t) * row` at three call sites. A running `int64_t off` plus
`off - row8` for the prefetch took the interior loop from 893 to **857 SASS instructions per
eight-token trip** (53.6 per element at `cpt = 2`), worth 2.6%-2.8% end to end. An intermediate
version clamped the prefetch offset with a 64-bit `max` instead of adding `a >= 8` to the guard;
that cost exactly what it saved (`ISETP`+`SEL` pairs replacing the `IMAD`s) and was dropped.

**3. Registers, and what they bought.** ptxas now reports **80** registers at `cpt = 2` and 168 at
`cpt = 4` (63 / 115 before the banks), i.e. ~25 resident warps instead of 32. That is the trade: a
quarter of the occupancy for eight-deep memory-level parallelism, and it wins by 1.02x-1.61x.
`cpt = 8` is no longer instantiated at all -- 231 registers, 6 warps, never competitive at any
shape -- which is also what pays for the fast path's code size in compile time (the whole extension
still builds in ~85s).

Result: **the VJP is at or below `cc1d_strict_det` at every shape** (0.69x-0.93x), 1.49x-1.61x
faster than the previous build at the two largest, and its own fast-math control is now *slower*
than it at the three largest -- see "Measured results".

#### The large tile lost, and the sweep says why

Shrinking the `[tiles, D, 5]` partial buffer by raising the token tile was the second half of the
identified fix, and it **does not work**. Full sweep at T=32768, D=2048, `cpt = 2`, 64 threads
(kernel / kernel + `part.sum(0)` fold, us):

| tile | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|
| us | 197/236 | 166/191 | **163/177** | 180/203 | 229/242 | 344/352 | 530/534 | 1021/1027 | 2006/2012 |

Past 64 the time grows roughly **linearly with the tile**, which is not what a latency or a traffic
problem looks like -- it is what running out of blocks looks like. This layout ties the tile to the
number of tokens one block walks, so tile 512 at this shape is 64 token-tiles x 16 channel groups =
1024 blocks of 2 warps over 148 SMs: under one wave, with nothing left to hide latency *between*
blocks. The eight-deep prefetch fixed the dependent chain inside a thread; it cannot manufacture
blocks. Shrinking the buffer therefore needs the tile decoupled from the walk length, which this
layout cannot express (see "Remaining gaps"). The partial buffer stays at 17% of the VJP's traffic
at the large shapes (29% at T=2048, where the tile is 16).

`bwd_plan` (the same sweep, tiles {8..2048} x {64,128} threads x {2,4} cpt): **(16,64,2) at
T <= 4096 and (32,64,2) above -- unchanged constants**, which is deliberate: the fold tree is
per-plan, so keeping them keeps `dw`/`db` bit-identical to the build this pass replaces, and they
are the per-shape best or a tie at five of six shapes.

| T | D=1024 best (kernel / +fold) | D=2048 best (kernel / +fold) |
|---|---|---|
| 2048 | (16,64,2) 11.6 / 17.4us | (16,64,2) 16.7 / 23.0us |
| 8192 | (32,64,2) 28.1 / 37.1us | (8,64,2) 56.3 / 68.9us |
| 32768 | (16,64,2) 91.2 / 105.4us | (32,128,2) 163.5 / 176.4us |

The one shape the rule gives up anything at is T=8192, D=2048 (3.5%), where tile 8 wins on the
kernel and hands part of it back on a taller fold.

#### What the previous layout was

`varlen_bwd2` -- the second VJP layout -- was **deleted** in the previous pass and stays deleted. It
put the channel group on `blockIdx.x` and the token tile on `threadIdx.x`, so the 32 lanes of a warp
each read a 16-byte vector one whole tile (`tile * D * 2` bytes) apart: 32 distinct cache lines per
access instead of 4, roughly 2x the DRAM bytes (32-byte sectors for 16-byte requests) and 8x the
transactions. `bwd_plan` selected it for every shape with `T*D <= 13M`, i.e. the whole small-prefill
range. Its `token_meta` prepass kernel went with it, and so did the `float xs[6][8]` staging array
that ptxas had been putting in *local memory* (a 208-byte stack frame with `LDL`/`STL` in the hot
loop). The surviving kernel puts channels on the lane axis exactly as the forward does, so every
access is a full-line burst.

### Decode

Two changes, both about launch cost rather than arithmetic. The kernel now writes `x` through to `out`
for padding lanes, which let `ops.update` delete the full-width `dst.copy_(x)` it had to issue before
every out-of-place decode -- a second kernel launch, and on a one-token decode a second kernel costs
about as much as the convolution. And `cpt` is a template parameter here too: at `cpt = 8` and D=1024
there are only 128 channel groups to spread over 148 SMs, so a one-row decode cannot fill the part
however the groups are split; at `cpt = 2` there are 512, and 32 lanes x 4 bytes is still a full-line
burst.

| N | D=1024 best | D=2048 best |
|---|---|---|
| 1 | (128,2) 1.58us | (128,2) 1.73us |
| 32 | (128,2) 2.05us | (32,8) 2.32us |
| 256 | (32,8) 2.74us | (32,8) 3.41us |

`decode_plan` returns `(128, 2)` below N=64 and `(32, 8)` at and above it: within 3% of the per-shape
best at all six.

### Two correctness fixes found on the way

- **`varlen` now refuses `out` aliasing `x`.** Forward is not in-place safe and never was: a tile
  reads three halo rows belonging to the previous tile, and the tile owning a sequence's cache line
  reads that sequence's last three inputs from wherever they are -- either can already have been
  overwritten with outputs by another block. `update` supports aliasing (one token, no halo) and the
  engine seam uses it; `varlen` raises instead of racing. Nothing in `integration.py` was calling it
  that way.
- **The sequence cursors are bounded.** `while (t >= end) { ++s; end = cu[s + 1]; }` walks off the end
  of `cu` if a caller passes `cu[nseq] < total`, and the old shared-memory fill had the same
  unguarded loop. The guards are `s + 1 < nseq` and `s > 0`, which cannot be checked on the host
  without a sync the CUDA-graph contract forbids, so a short `cu` is now bounded caller error rather
  than an out-of-bounds read.

### Rejected

- **A CUTLASS/tcgen05 rewrite.** No matrix multiply in this op; tcgen05 has nothing to accelerate and
  would add a header dependency for zero benefit.
- **Keeping `varlen_bwd2` as a small-shape specialization.** Its access pattern is wrong by
  construction, and the replacement beats it at exactly the sizes it was selected for (74.6 -> 24.0us
  at T=2048, D=2048). Two layouts to choose between was itself the bug: the plan function was picking
  the uncoalesced one for the whole small-prefill range.
- **A shared-memory staged forward, mirroring upstream's channel-last kernel.** Upstream stages a
  (64 tokens x 64 channels) tile in shared memory and transposes roles so each thread owns one channel
  x 32 tokens. That exists to make the halo free *given* that their thread layout puts tokens in
  registers; this package already reads each input exactly once per tile with the window carried in
  registers, so staging would buy only `3/tile` of reads for two barriers and ~10KB of shared memory
  per block. Their instruction count says the same thing from the other side: of their 25.0 per
  element, ~16 are the staging (40 `LDS` + 37 `STS` per thread) and 9 the arithmetic, where this
  package spends 21 on arithmetic and ~4 on everything else.
- **Keeping round 2's two-bucket backward tile rule.** Rejected on measurement at the RL shapes: it
  put T = 16384 at a partial-buffer height of 512, which is inside the band where ATen's `part.sum(0)`
  costs ~2.6x more per partial row than at 1024, and cost 19.2% (D=1024) and 12.1% (D=2048). See
  ["What round 3 changed"](#what-round-3-changed-the-backwards-token-tile-and-the-aten-fold-behind-it).
- **A larger backward token tile to shrink the `[tiles, D, 5]` partial buffer** -- attempted again
  this pass, with the reverse walk pipelined first (which was the stated reason the previous attempt
  failed), and rejected again on a full tile sweep out to 2048. Past tile 64 the kernel time grows
  roughly linearly with the tile: 163us at 32, 229 at 128, 530 at 512, 2006 at 2048 (T=32768,
  D=2048). The cause is not the serial chain this pass fixed but the block count -- the tile is also
  the number of tokens one block walks, so tile 512 is one under-filled wave of 1024 two-warp blocks
  over 148 SMs. The table is in "The large tile lost, and the sweep says why"; decoupling the two
  needs a layout this one cannot express.
- **Clamping the backward prefetch offset instead of guarding the fast path with `a >= 8`.** The
  64-bit `max` per token cost exactly what removing the three `IMAD.WIDE` saved (893 SASS
  instructions per trip either way); moving the condition into the fast-path guard made it free.
- **Recipe v2 as the default, or recipe v2 in the backward.** v2 is declared and measured (it is
  1.04x-1.09x faster than v1 and lands within 1%-9% of the shipped fast-math `causal_conv1d` on the
  same layout), but which arithmetic the trainer and engine run is a recipe decision, not a kernel
  one: it changes every gradient and every logit this op feeds, so it is put on the table rather
  than taken. A v2 backward would additionally need its own VJP (the VJP recomputes the
  pre-activation and would have to recompute it in v2's schedule) and its own battery.
- **Doubling every launch-config family for "more tuning coverage."** Unchanged from the first pass:
  under this machine's contention a doubled `conv_bwd.cu` overran a 600s compile budget, and a build
  aborted mid-compile leaves a stale `torch.utils.cpp_extension` `FileBaton` `lock` file that hangs
  the next build until it is removed by hand.
- **`--use_fast_math` or `__expf` anywhere in the shipped kernels.** The control build exists and is
  ~1.06x-1.13x faster on the forward; it is a different op and is never dispatched. (`__fmaf_rn` is
  no longer on this list: it is not fast math, and "Arithmetic version 2" says why a *declared*
  contraction is a different thing from a compiler-chosen one. It is still not in the default
  recipe.) The backward's case changed outright this pass and is settled below under "Remaining
  gaps": its fast-math control is now **slower** than the shipped kernel at the three largest
  shapes.

## Baseline build

`causal_conv1d` is not installable into `.venv-sm100` (the only wheel on this machine is a
third-party fork built against torch 2.11, in `/home/akj2/SkyRL/.venv`), and the previous pass's
numbers for it therefore came from a *different interpreter on a different lease*, which the
measurement policy does not allow. It is now built from upstream source
(`github.com/Dao-AILab/causal-conv1d`) against this repo's pinned torch for `sm_100a` by
`_build_causal_conv1d.py`, bf16/bf16 width-4 instantiations only (the full dtype cross-product is
what makes upstream's shipped `.so` 387MB), in two flavors from the identical sources:

| flavor | nvcc profile |
|---|---|
| `cc1d_fast` | upstream's own `setup.py` flags, including `--use_fast_math` -- what the shipped wheel is |
| `cc1d_strict` | `build_cache.NUMERICS_FLAGS` (`--ftz=false --fmad=false`), no fast math -- the profile this package must compile under |

```sh
git clone --depth 1 https://github.com/Dao-AILab/causal-conv1d      # v1.7.0, cd81f04, this pass
python -m isoexec.ops.gdn.conv_sm100._build_causal_conv1d --src <causal-conv1d checkout> --out <build root>
# the previous build and the fast-math control, each under its own extension name:
python -m isoexec.ops.gdn.conv_sm100._build_variant --name conv_prev --src <pre-edit csrc copy> --out <variants>
python -m isoexec.ops.gdn.conv_sm100._build_variant --name conv_ours_fastmath --fastmath --out <variants>
# The RL matrix (README's primary table). `--rl` is RL_DECODE_B x RL_PREFILL_T at both deployed-TP
# geometries; the device-health guard refuses a hot or down-clocked card before anything is timed.
python tools/gpu_lease.py --gpu-uuid <uuid> -- .venv-sm100/bin/python \
    -m isoexec.ops.gdn.conv_sm100.bench_vs_causal_conv1d --rl --cc1d-dir <build root> \
    --prev-so <variants>/conv_prev/conv_prev.so \
    --ours-fastmath-so <variants>/conv_ours_fastmath/conv_ours_fastmath.so --out report.json
```

`_build_variant.py` is new in this pass and is what removes the last methodological caveat: it
builds *this package's own* `csrc` (any snapshot of it) under a different extension name, so the
"before" column and the fast-math control are ordinary providers in the same process and the same
alternation as everything else. CPython caches an extension module by name, which is why the
previous pass had to measure its before/after column in a second interpreter and record that as a
deviation. **There is no such deviation in this pass's tables.**

Both flavors are loaded by path into the same interpreter as `ours`, so candidate and baselines are
one process, one lease, one GPU UUID, alternating order -- the comparison the first pass could only
flag as a caveat. `cc1d_*_cl` feeds the baseline our own `[T, D]` buffer as a `[1, D, T]` channel-last
view (same bytes, no transpose); `cc1d_fast_cf` is upstream's channel-first kernel on a transposed
contiguous copy, which is its fastest layout but not the one this op's caller presents.

Correctness of the wiring was checked before timing: upstream's forward and decode agree with this
package **bit for bit** at the shapes checked, and its backward agrees to 6.1e-5 relative (strict) /
2.0e-3 (fast) on dx.

## Measured results (round 2): the {2048, 8192, 32768} x {1, 32, 256} sweep

**This section is round 2's sweep, kept for continuity and for the before/after and fast-math control
columns it carries; ["The RL matrix"](#the-rl-matrix) is the primary table.** Its decode axis stops at
256 rows and its prefill axis omits 4096 and 16384, which is where round 3 found the backward plan
wrong. One number in it is superseded: the backward at T = 16384 (not in this sweep) took tile 32 and
now takes tile 16, which is 12-19% faster.

Ten CUPTI device-kernel-duration samples per (case, provider) after 5 untimed warmups, median
reported, **every provider of a case in one interleaved rotation in one process, one lease, one GPU
(`GPU-087b0f09`, B200)**, rotation reversed every other case, summing every kernel an iteration
launches.

That rotation is load-bearing and is why this pass's tables are not the previous pass's tables with
a column added. A provider's CUPTI number depends on *how many providers share its rotation*,
because a shorter rotation leaves more of the input L2-resident -- so a number may only be compared
against another number from the same run. The previous pass had to time its `before` column in a
second interpreter (CPython caches an extension module by name) and recorded that as its one
deviation from alternating order. `_build_variant.py` removes the deviation: the previous build is
compiled from a snapshot of its own sources under a *different extension name* and loaded by path
(`--prev-so`), so **`before` is an ordinary provider in the same rotation as everything else**, and
every number below was taken in one run. `ours_fastmath` is this package's current sources under
`--use_fast_math` (`--ours-fastmath-so`): **diagnostic only, never dispatched**, present so that
"plan" and "numerics" can be separated instead of argued about. `ours_v2` is recipe v2 -- a
different declared arithmetic, not a faster build of `ours`.

Two rows are their own control: **decode and the v1 forward are unchanged code on unchanged plans
this pass**, and `before` reproduces `ours` at every one of those twelve shapes to within 5%. A
methodology that could not do that could not be trusted on the backward either.

**Decode** (`ops.update`, out of place, one token per batch row):

| B | D | before | **ours (v1)** | ours_v2 | cc1d_fast | cc1d_strict | vLLM Triton | ours / best baseline |
|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 1.70 | **1.66** | 1.54 | 2.78 | 2.62 | 1.98 | **0.84x** |
| 32 | 1024 | 2.19 | **2.05** | 2.05 | 3.18 | 3.34 | 2.50 | **0.82x** |
| 256 | 1024 | 2.80 | **2.96** | 3.01 | 4.75 | 4.90 | 3.65 | **0.81x** |
| 1 | 2048 | 1.65 | **1.68** | 1.65 | 2.85 | 2.82 | 2.08 | **0.81x** |
| 32 | 2048 | 2.30 | **2.40** | 2.34 | 3.52 | 3.57 | 2.75 | **0.87x** |
| 256 | 2048 | 3.50 | **3.57** | 3.41 | 6.96 | 7.12 | 5.12 | **0.70x** |

Still the fastest provider at every shape against every baseline, including `cc1d_fast`, which the
numerics gap would otherwise favour. Unchanged from the previous pass, as the `before` column says.

**Prefill forward** (`ops.varlen`, one packed sequence, no carried state):

| T | D | before | **ours (v1)** | **ours_v2** | cc1d_strict_cl | cc1d_fast_cl | cc1d_fast_cf | ours_fastmath | memcpy |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 4.50 | **4.54** | **4.32** | 6.56 | 4.64 | 3.68 | 4.32 | 2.56 |
| 8192 | 1024 | 10.72 | **10.75** | **10.14** | 15.01 | 10.03 | 9.02 | 9.78 | 4.66 |
| 32768 | 1024 | 37.57 | **37.73** | **34.78** | 50.08 | 35.23 | 37.20 | 33.63 | 23.07 |
| 2048 | 2048 | 7.04 | **7.01** | **6.59** | 9.17 | 5.97 | 5.02 | 6.59 | 3.20 |
| 8192 | 2048 | 19.25 | **18.82** | **17.60** | 26.27 | 17.70 | 14.42 | 17.01 | 7.60 |
| 32768 | 2048 | 69.29 | **69.17** | **64.32** | 92.91 | 65.90 | 55.73 | 61.87 | 44.10 |

Ratios, which is what the table is for:

| T | D | v1 / strict_cl | v1 / fast_cl | **v2 / fast_cl** | v1 / v2 | v2 / ours_fastmath |
|---|---|---|---|---|---|---|
| 2048 | 1024 | 0.69x | 0.98x | **0.93x** | 1.05x | 1.00x |
| 8192 | 1024 | 0.72x | 1.07x | **1.01x** | 1.06x | 1.04x |
| 32768 | 1024 | 0.75x | 1.07x | **0.99x** | 1.09x | 1.03x |
| 2048 | 2048 | 0.76x | 1.17x | **1.10x** | 1.06x | 1.00x |
| 8192 | 2048 | 0.72x | 1.06x | **0.99x** | 1.07x | 1.03x |
| 32768 | 2048 | 0.74x | 1.05x | **0.98x** | 1.08x | 1.04x |

Read that as three separate facts. (1) Under matched numerics the plan is **1.32x-1.45x faster than
Tri Dao's kernel** at every shape, unchanged. (2) v1 against the *shipped* wheel is 0.98x-1.17x, and
the `ours_fastmath` control says the residual is arithmetic: with fast math on our side too the same
plan is 1.04x-1.07x faster than `cc1d_fast_cl` at five of six shapes. (3) **Recipe v2 collects most
of that residual without fast math**: 1.05x-1.09x faster than v1, 0.93x-1.10x of the shipped
fast-math channel-last kernel -- faster at four shapes, within 1% at a fifth, and 1.10x at the one
small D=2048 shape -- and within 0%-4% of our own
fast-math build -- i.e. of the gap between the mandated profile and fast math, the three `fma.rn`
are most of it and `expf`/FTZ are the rest. Upstream's channel-*first* kernel is still ahead at four
of six shapes; it reads a transposed contiguous copy this op's caller does not have.

vLLM's Triton kernel -- the path vLLM actually dispatches for Qwen3.5 GDN on B200; there is no CUDA
`causal_conv1d` op in that build at all, only a CPU one -- is 32.8 / 122.0 / 464.8us at D=1024 and
65.8 / 236.8 / 923.2us at D=2048: **7.2x to 13.4x slower** than this package.

**Prefill backward** (the VJP alone: dx, dw, db, including the `part.sum(0)` fold). `cc1d_*_det` is
upstream's deterministic workspace-and-fold path, the like-for-like comparison; `cc1d_fast_atomic` is
its default `atomicAdd` path, which is not deterministic and which this op may not use, shown for
context:

| T | D | before | **after** | cc1d_strict_det | cc1d_fast_det | cc1d_fast_atomic | ours_fastmath | **vs strict** | vs fast | before / after |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 17.94 | **17.47** | 22.69 | 16.38 | 8.24 | 16.96 | **0.77x** | 1.07x | 1.03x |
| 8192 | 1024 | 40.64 | **37.15** | 45.30 | 26.59 | 21.04 | 35.70 | **0.82x** | 1.40x | 1.09x |
| 32768 | 1024 | 158.38 | **105.78** | 139.79 | 81.26 | 101.39 | 103.26 | **0.76x** | 1.30x | **1.50x** |
| 2048 | 2048 | 24.03 | **23.30** | 33.46 | 20.03 | 12.66 | 22.21 | **0.70x** | 1.16x | 1.03x |
| 8192 | 2048 | 83.55 | **70.83** | 74.96 | 44.26 | 38.96 | 70.35 | **0.94x** | 1.60x | 1.18x |
| 32768 | 2048 | 284.56 | **176.83** | 245.98 | 134.83 | 190.91 | 173.77 | **0.72x** | 1.31x | **1.61x** |

**The VJP is now at or below `cc1d_strict_det` at every shape** (0.70x-0.94x), where the previous
build was 11%-15% behind at the three largest. The gain is 1.50x and 1.61x at the two largest shapes
and 3% at the smallest, which is the shape of the fix: the eight-deep prefetch matters exactly where
there is DRAM latency to hide, and at T=2048 the whole working set is L2-resident.

And the control moved, which is the other half of the story: `ours_fastmath` used to be within 1% of
`ours` at five of six shapes (the previous pass's evidence that the kernel was latency bound, not
arithmetic bound). It is now **1%-5% faster** than `ours`. That is the expected signature of a kernel
that stopped waiting on memory and started issuing instructions -- and it also bounds what the open
arithmetic question is worth: **at most 2%-5%**, not the 1.7x the numerics cost upstream's VJP. See
"Remaining gaps".

### Bytes moved and achieved bandwidth

Nsight Compute cannot collect counters on this machine (`ncu 2026.1.0.0` fails with "Failed to prepare
kernel for profiling / Unknown error on device 0" for every kernel, with or without
`--clock-control none`, although `RmProfilingAdminOnly` is 0), so DRAM bytes are computed from the
access pattern rather than counted, and the streaming ceiling is measured with a device-to-device copy
of the same byte volume on the same device in the same lease.

Forward moves `(1 + 3/tile) * T*D*2` read + `T*D*2` written -- each input is read once per tile plus
the three-row halo, each output written once. (Adjacent tiles on one channel slab are scheduled back
to back, so much of that halo is an L2 hit, which makes these read numbers an upper bound on DRAM
traffic.)

| T | D | tile | bytes moved | minimum | over minimum | achieved | memcpy of 2*T*D*2 | % of ceiling |
|---|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 4 | 11.5 MB | 8.4 MB | 1.38x | 2.56 TB/s | 3.47 TB/s | 74% |
| 8192 | 1024 | 8 | 39.8 MB | 33.6 MB | 1.19x | 3.70 TB/s | 7.23 TB/s | 51% |
| 32768 | 1024 | 16 | 147 MB | 134 MB | 1.09x | 3.90 TB/s | 5.83 TB/s | 67% |
| 2048 | 2048 | 4 | 23.1 MB | 16.8 MB | 1.38x | 3.34 TB/s | 5.24 TB/s | 64% |
| 8192 | 2048 | 8 | 79.7 MB | 67.1 MB | 1.19x | 4.21 TB/s | 8.83 TB/s | 48% |
| 32768 | 2048 | 16 | 294 MB | 268 MB | 1.09x | 4.24 TB/s | 6.07 TB/s | 70% |

Two readings of that table matter. First, only the last row of each D is a DRAM measurement at all:
B200's L2 is 126MB, so every smaller working set is cache resident, which is why `memcpy` reports 8.83
TB/s at one size and 5.83 TB/s at a larger one. **6.1 TB/s is this device's measured streaming
ceiling**, not the 8 TB/s on the spec sheet, and the forward reaches 70% of it at the only shape where
DRAM is unambiguously the resource -- up from 55% before the previous pass. Second, the issue roofline now
sits at a comparable distance: at 26.6 instructions per element and 148 SMs x 4 schedulers x 32 lanes
x ~1.97 GHz = 3.72e13 thread-instructions/s, the forward's floor is 48.0us at T=32768, D=2048 against
69.17us measured (69% of the issue ceiling) and 12.0us against 18.82us at T=8192 (64%). Being at 70%
of bandwidth and 69% of issue simultaneously is what "balanced" looks like; before the previous pass
the same shape was at 55% of bandwidth and 87% of a much higher instruction count. Recipe v2's floor
is 42.4us at 23.5 instructions per element, against 64.32us measured -- the same 66%, which says v2
is the same plan with less arithmetic in it, not a different balance.

Backward moves `x` + `dy` read and `dx` written (6 bytes/element) plus the `[tiles, D, 5]` fp32
partial buffer, written by the kernel and read back by the fold:

| T | D | tile | bytes moved | of which the dw tree | after (us) | achieved | % of 6.1 TB/s ceiling |
|---|---|---|---|---|---|---|---|
| 2048 | 1024 | 16 | 17.8 MB | 29% | 17.47 | 1.02 TB/s | 17% |
| 8192 | 1024 | 32 | 60.8 MB | 17% | 37.15 | 1.64 TB/s | 27% |
| 32768 | 1024 | 32 | 243 MB | 17% | 105.78 | 2.30 TB/s | 38% |
| 2048 | 2048 | 16 | 35.7 MB | 29% | 23.30 | 1.53 TB/s | 25% |
| 8192 | 2048 | 32 | 122 MB | 17% | 70.83 | 1.72 TB/s | 28% |
| 32768 | 2048 | 32 | 486 MB | 17% | 176.83 | 2.75 TB/s | 45% |

At the one shape where DRAM is unambiguously the resource the VJP now moves 486MB at **2.75 TB/s, up
from 1.71 TB/s** -- a 1.61x improvement on exactly the axis the diagnosis named. The issue side is
what it is now bounded by: at 53.6 SASS instructions per element (`cpt = 2`, measured on the interior
loop) T=32768, D=2048 has a floor of 96.6us of issue against 163.0us of kernel time (59%) plus 13.8us
of fold -- so **~60% of issue and 45% of bandwidth**, against ~40% and 28% before. The remaining
17% that is the weight-gradient tree is the price of a fixed reduction order (upstream's
deterministic path pays the same kind of cost, with a 4x smaller buffer because its token tile is
128), and the tile sweep above is why this layout cannot buy it back.

## Determinism relations gated

All **eleven** v1 battery tests pass on a leased B200 (clean, uncontaminated lease; `OK 11 tests`,
exit 0) on the final build -- re-run in round 3 after the `bwd_plan` change, which is the change the
last of the eleven exists to gate -- and recipe v2's own eight pass beside them (`OK 8 tests`):
recipe accuracy vs float64 and bitwise equality to ATen's own fp32 mul/add chain on the linear
(no-activation) path (SiLU is not claimed bitwise-equal to ATen's fused SiLU, matching conv_sm90);
batch/pack/position/plan invariance (150 packing x plan combinations: ten plans covering six token
tiles that are not multiples of each other, all three block widths and all three per-thread channel
widths, since tile and vector width are both free parameters now); split-anywhere + carried-state
round-trip against the trainer forward across three state layouts (120 cases); many sequences resumed
in shuffled packs across eight plans (192 sequence-recoveries total); decode batch invariance (N in
{2,8,64,512} bitwise equal to N=1); inf/NaN/signed-zero/subnormal hazards reproduced identically by
decode and varlen; CUDA graph replay bitwise equal to eager with fresh inputs under
`sync_debug_mode="error"`; backward dx/dw/db vs float64 autograd over 6 ragged packs x dtypes x bias x
activation; **`dx` invariance to the backward execution plan** -- the new one: the interior fast path
is bitwise equal to a single-tile plan that puts every token on the general path, over 280 (pack x
dtype x bias x activation x plan) runs, which is the permanent regression test for the pipelined
reverse walk; the fixed weight-gradient reduction tree folding to identical bits across repeat
launches; and the degenerate-shape/layout refusals. See [tests/README.md](tests/README.md) for the claim -> test
mapping.

**The redesign is additionally gated on bit-equality with the build it replaced.** The battery proves
internal invariance and the ATen oracle, which a coordinated change to every kernel could in principle
satisfy while moving the bits. So both compiled `.so`s were run side by side on one leased GPU over
6276 comparable tensors -- forward stateless and stateful across three conv-state layouts, every plan
both builds instantiate, nine packs including empty and single-token sequences, both dtypes, bias on
and off, SiLU on and off, decode at six batch sizes in and out of place, plus the final conv state
after every stateful call, and one input tensor built entirely from hazard bit patterns (NaN payloads,
+/-Inf, +/-0, bf16 and fp32 subnormals, max and min normals -- exactly what `--ftz=false` is for, and
what random tensors never contain) -- and **every forward, decode and conv-state tensor is
bit-identical**: `fwd` 648/648, `fwdst` 1944/1944, `fwdstate` 1944/1944, `dec` 864/864, `decstate`
864/864. The 12 backward tensors also matched, which is a coincidence of the two plans tiling
identically at the shapes checked, not a contract: backward carries none.

The same dump also cross-checks the *new* degree of freedom against itself: the 4536 forward and
conv-state tensors produced at `cpt = 4` are bitwise equal to the `cpt = 8` ones, so the per-thread
vector width is execution-only in the same sense the tile is.

### This pass: the VJP replan is gated on `dx` bit-identity, and `dw`/`db` did not move either

The backward's contract is a *fixed per-plan* weight-gradient tree plus the float64 gate, so its
`dw`/`db` bits are allowed to move when a plan constant moves (the tile count is the height of
`part.sum(0)`). **`dx` is not**: each token's `dx` is `w3*dz_t + w2*dz_{t+1} + w1*dz_{t+2} +
w0*dz_{t+3}` in that order, and every tile recomputes the halo `dz` identically, so no legal
execution plan may move a single bit of it. That is what makes `dx` the right gate for a rewrite of
the reverse walk, and `_bwd_bit_identity.py` runs it against the previous build's own compiled `.so`
in one process on one GPU -- not against a re-derivation:

- 5 packs (one long sequence; two long; a ragged 10-sequence pack; a pack of nothing but sequences
  shorter than the window; a pack whose lengths straddle every tile under test) x D in {256, 1024} x
  {bf16, fp32} x bias on/off x SiLU on/off x 6 plans both builds instantiate = **480 comparisons**;
- **`dx` bit-identical in 480/480.** So are `dw` and `db` (480/480), because this pass deliberately
  did not change `bwd_plan`'s constants -- the sweep said the old ones are still the best or a tie at
  five of six shapes, so there was no reason to move the fold tree. Anyone holding golden gradients
  from the previous build sees no change at all from this pass.
- The `a >= 8` guard added for the unclamped prefetch is covered by the same run: `short_only` and
  the ragged packs put tiles in the first eight tokens of the pack, which take the general path.
- The same script states the *other* half of the contract as a measurement instead of a claim. Within
  one build, run each pack at `bwd_plan`'s tile and at a deliberately different one (16 vs 64):
  **`dx` is bitwise equal at all five packs** -- it is a per-token expression every tile recomputes
  identically, so no execution plan may move it -- while `dw`/`db` differ in ~3450 of 4096 elements
  with a max relative delta of 7e-5 to 1.4e-3, which is exactly the freedom the per-plan fold tree
  has and the reason backward carries no cross-plan bitwise contract.

`_bwd_bit_identity.py` is the cross-*build* half of this; the cross-*plan* half is now a battery test
(`test_backward_dx_is_plan_invariant_interior_and_general`), so a future edit to the reverse walk is
caught by `pytest` alone even without a second build to compare against.

Recipe v2's battery is separate and makes no bitwise claim against v1 -- see "Arithmetic version 2".
`OK 8 tests` on the same lease.

## The device-health guard

`tools/gpu_lease.py` selects a device on **idleness alone**, and that is not enough on this machine.
During this round the logprobs op agent was handed a B200 at 67 C whose SM clock had collapsed from
1965 MHz to 195 MHz under `HwThermalSlowdown`; only a drift witness caught it. `GPU-e8754e6d` idles
30-35 C above the other six here (63 C against 26-31 C, confirmed with `nvidia-smi` while all seven
were idle) and the lease hands it out repeatedly. An idle-but-hot card passes every check the lease
makes, and a screen that *ranks* configurations is exactly what it corrupts silently.

`bench_common.py` now carries three mechanisms, used by `bench_vs_causal_conv1d.py` and
`_tune_probe.py`:

- `require_healthy_gpu()` **before anything is timed** -- refuses (or waits) on temperature above
  45 C, on a thermal-throttle bit, or on an SM clock already pinned below 60% of the card's maximum.
  `SwPowerCap` is deliberately not a refusal (a B200 at its power limit is the operating point
  production runs at, so it is recorded and marked); thermal slowdown is a transient, and invalidates.
- `gpu_health()` recorded **with every cell** -- temperature, SM clock, the card's max clock, power,
  and the decoded throttle reasons -- so a card that heats up mid-sweep is caught per cell instead of
  being averaged in. Printed on every line of the log and written into the JSON.
- `witness_us()` -- a **fixed-shape** torch call measured beside every cell, in its own
  one-provider session so it does not change the rotation and therefore does not change the published
  numbers. It is the only quantity in the report that is the same work in every cell, so it is the
  only one comparable *across* cells: a cell whose witness moves more than 3% from the sweep's median
  is reporting a different machine than its neighbours.

Round 3's published measurement run reported 28-30 C, 1965 MHz and no throttle bit in every one of
its 24 cells, with 0 of 24 outside the witness tolerance; the tune probe ran on `GPU-087b0f09` at
26 C. **This is a machine-wide hazard, not a conv-specific one.**

## Tests

See [tests/README.md](tests/README.md) for numerical and integration coverage: the v1 battery
(`test_conv_sm100_gpu.py`, 13 tests -- round 4 added `test_fold_kernel_is_the_declared_tree` (828 runs
bitwise equal to a torch transcription of the tree, every execution variant) and
`test_autograd_dw_db_are_the_tree_of_the_partials`), recipe v2's own battery (`test_recipe_v2_gpu.py`, 8
tests), the CPU declaration contract (`test_contract_cpu.py`), and three scripts that need a second
compiled build or a baseline: `_bwd_bit_identity.py` (`dx` and partial rows bit-identical to the previous
build, `dw`/`db` == the declared tree), `_fwd_bit_identity.py` (every forward output and state tensor
bit-identical to the previous build) and `_bwd_gate.py` (no ATOM/RED in the SASS; accuracy vs float64
and vs `cc1d_strict`).

## Remaining gaps / caveats

- **Where this package stands at the RL shapes** (round 4, ["Results"](#results-round-4)). Decode: 8 of 8
  at or below 0.80 against every baseline. Prefill forward: 8 of 8 at or below `cc1d_strict_cl`
  (0.635-0.678), 7 of 8 at or below the shipped `cc1d_fast_cl` (0.941-0.990, the eighth 1.019), 1.09-1.18
  above the channel-first `cc1d_fast_cf` at six cells (a layout the caller does not have). Prefill
  backward: 8 of 8 at or below `cc1d_strict_det` (0.50-0.73), 2 of 8 at or below `cc1d_fast_det`
  (0.83, 0.96), 1.03-1.25 at the other six.
- **The backward's remaining gap to `cc1d_fast_det` is the kernel's latency-bound structure, with a
  fold that is cold-read bound.** Counters in "Round 4": 80 registers, 21-25 resident warps, long
  scoreboard 25-30%, DRAM 22-37%; the fold is 4-13 us in situ. Three things are on the table in order of
  size: (1) fuse the fold into the VJP kernel (last-block-done ticket, atomic-counter free of float
  atomics; designed, not built; <= 4-8 us); (2) the `[tiles, D, 5]` buffer's own traffic and the
  per-tile prologue (halo `dz`, priming), ~15 of 69 instructions per element at tile 16; (3) address
  arithmetic, ~8.5 of 38.6 interior instructions. The arithmetic is not a lever any more: `ours_fastmath`
  (`MUFU`/FTZ, excluded by the contract) is 0-6% ahead.
- **The backward is not part of the bitwise contract (user decision, round 4)**: no atomics is the
  hard requirement (`_bwd_gate.py`, 0 `ATOM`/`RED` in the whole extension); the fixed-order fold tree and
  the `dx` / partial-row bit-identity gates remain as regression tests. Anyone holding golden `dw`/`db`
  from round 3 sees them change at every shape; `dx` and every forward/decode tensor are unchanged
  (forward: 2240 comparisons vs the round-3 build, 0 differing).
- **Staged-halo forward and 16-byte forward lanes were measured and rejected** (README "Round 4", items
  5): slower at every RL cell.
- **`cc1d_fast_atomic` is not a target.** Upstream's *default* backward is 1.6x-2.0x faster than its
  own deterministic path because it accumulates the weight gradient with `atomicAdd`, so the result
  depends on block completion order. This package's contract forbids it; the deterministic column is
  the honest comparison.
- **Nsight Compute works** (docs/sm100-profiling.md: `TMPDIR` private dir) and is what round 4's counter
  figures come from (it locks base clocks, so its times are ~5% above the CUPTI tables). The older
  bytes table below is analytic and predates it. Every *time* here is a
  CUPTI device-kernel duration.
- **`part.sum(0)` is not the tree an earlier revision of this file described.** It is ATen's reduction
  over the tile axis: deterministic for a fixed shape and torch build, which is what the contract
  needs and what the test checks, but not a left-to-right ascending sum. Writing the fold as a small
  kernel of this package's own would make the documented order the one that runs and is likely faster
  than the generic reducer at `[1024, 10240]`; it is not done.
- **Round 3 DID change `bwd_plan`'s tile, so `dw`/`db` move at 8192 < T <= 16384.** That is the
  declared freedom (a fixed per-plan fold tree, not a cross-plan bitwise contract) and it is measured
  rather than asserted: `dx` 480/480 bit-identical, and cross-plan `dx` bitwise equal at all five
  packs while `dw`/`db` differ in ~1500-3500 of 4096 elements at 7.2e-5 to 1.4e-3 relative. The csrc
  did not change at all this round, so every forward, decode and conv-state tensor is bit-identical by
  construction and the 6276-tensor bit set does not need re-running. Anyone holding golden `dw`/`db`
  from round 2 at a shape in that range sees a change; `dx` and all forward outputs are untouched.
- **Every number in this pass's tables comes from one interleaved rotation in one process**, including
  the `before` column: `_build_variant.py` compiles the previous sources under another extension name,
  which removes the previous pass's one documented deviation from alternating order. This matters more
  than it sounds: a provider's CUPTI number depends on how many providers share its rotation, because
  a shorter rotation leaves more of the input L2-resident. Numbers from this pass's tables must not be
  compared against the previous pass's tables element by element -- the rotation is longer now (a
  `before`, an `ours_v2` and, on the forward, a rebuilt control) -- which is why the `before` column
  is carried rather than the old published figures.
- **Recipe v2 is an option with an unfinished edge**: it exists for the forward and decode kernels
  only, is instantiated for a subset of launch configs (a config outside that set refuses), and the
  trainer's autograd path ignores it. Making v2 the default would need a v2 VJP (the VJP recomputes
  the pre-activation) and a decision that is the recipe's to make, not the kernel's.
- **`_tune_probe.py` must use CUPTI, not CUDA events.** The event round trip on this machine has a
  ~13us floor, which hides a 2us decode kernel completely and compresses every forward config at
  T <= 8192 into one indistinguishable band; the first version of this sweep was read that way and
  ranked configs on noise.
- No FlashLinearAttention (`fla`) install is reachable from this environment, so that baseline line is
  covered by the vendored vLLM Triton pair and Tri Dao's package.
- Prefix-cache (APC) block addressing and speculative multi-token decode are refused by the adapters,
  matching conv_sm90 exactly (same `NotImplementedError` messages).
- Registry wiring beyond `spec.py`/`integration.py` is not this package's job:
  `ops/_dispatch.FAMILIES["conv"]` already names `gdn.conv_sm100` on the sm100 row.
- **Lease/build traps on this machine** (recorded so they are not rediscovered): `nsys profile`
  re-parents its target and gets the run rejected by `tools/gpu_lease.py`'s ancestry walk, so
  measurement goes through in-process CUPTI; a build killed mid-compile leaves a stale non-`flock`
  `FileBaton` `lock` file that hangs the next build until removed by hand; two leases in round 2 and
  two more in round 3 were rejected as contaminated within seconds of starting, so expect to pin
  `--gpu-uuid` to a GPU that `nvidia-smi` shows at 4 MiB; **and the lease does not check whether that
  GPU is thermally healthy** -- `GPU-e8754e6d` idles 30-35 C above the other six and a card in
  `HwThermalSlowdown` idles at 195 MHz instead of 1965. See ["The device-health
  guard"](#the-device-health-guard); `_build_causal_conv1d.py` needs a fresh `causal-conv1d` checkout
  (v1.7.0, `cd81f04`) since nothing is vendored, and both flavours build in ~3 minutes off-lease.

## Review

A Fable reviewer was given this pass's profile data (instruction counts, register/occupancy figures,
byte accounting, the full sweep) before the second iteration. Its findings, and what came of them:

- **"Occupancy, not instruction count, is what is left in the forward"** -- it derived the per-pipe
  rooflines (issue binding at ~324 cycles per token, ALU second at ~70% of issue, MUFU not a concern)
  and pointed out that the reducible instructions sit on the second-most-loaded pipe, so cutting them
  lowers both ceilings together. Acted on: the `cpt` knob and the packed `widen_vec`, worth 4%-25%.
- **"The small-tile sweep result is about warps in the grid, not resident warps"** -- at T=2048,
  D=1024 even tile 8 gives 1024 warps for 592 schedulers, so kernel time is one warp's critical path
  plus launch. This is why the tile rule is written the way it is, and why the two smallest shapes sit
  at 33%-48% of both rooflines.
- **"`varlen` accepts `out` aliasing `x` and the forward is not in-place safe"** and **"a short `cu`
  walks off the end"** -- two real defects, both fixed above.
- **"`part.sum(0)` is not the documented tree"** -- correct; the description is fixed and the
  discrepancy recorded.
- **"The backward exposes two DRAM latencies per token and nothing pipelines across the reverse
  walk"** -- the diagnosis the `ours_fastmath` control then confirmed independently. **Acted on in
  this pass, and it was right about the cause**: the interior fast path with an eight-slot rotating
  bank and the loads issued eight tokens ahead is worth 1.50x-1.61x at the two largest shapes and put
  the VJP below `cc1d_strict_det` everywhere. The second half of its prescription -- "then a large
  tile" -- is the part that did not survive contact: with the chain pipelined, the tile sweep out to
  2048 shows time growing linearly with the tile, because the tile is also the block count. Recorded
  under "The large tile lost, and the sweep says why".
- **"Your bit-identity corpus has no subnormals, NaN payloads or signed zeros"** -- correct, and
  exactly where `--ftz=false` bites. The corpus now carries a hazard-pattern tensor.
- **"You are over-claiming that the residual forward gap is numerics"** -- it was, at the time: ~11 of
  the then-40.5 instructions per element were plan-side overhead. Removing them, and then building the
  control, is what turned the claim into a measurement.
- Not taken, with reasons above: `.f32x2` `.rn` packed taps and a re-expressed `expf` (both would
  change the contract's wording from "libdevice `expf`" to "these bits", which is not a kernel
  decision); `__fmaf_rn`/`__expf` in the **backward** (still a contract question, and this pass's
  rebuilt control bounds it at 1%-5%, so it is now declined on evidence rather than deferred); a
  hand-written fold kernel; templating on D for immediate offsets; and the shared-memory transpose.
  `__fmaf_rn` in the **forward** was taken -- but as a separately declared recipe with its own impl
  id and its own battery, never as a change to v1.
- Not done: the ncu pass it ranked first. The counters do not work on this machine (above), which is
  why the occupancy numbers here are ptxas-theoretical and the byte counts analytic.

## Cleanup-preserved development conclusion

README records short-conv v1 bit identity to SM90, optional v2 recipe, round-four packed FP32 fold and register cap, forward/backward/decode tradeoffs and rejected variants. This records the historical experiment conclusion while standalone runs, logs and tuning scripts are removed. Existing numerical contract and measured tables above remain the source of detailed conditions; production selection is governed by the current resolver/model route.
