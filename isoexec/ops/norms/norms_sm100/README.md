> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# Blackwell norm kernels (`norms_sm100`)

## Cleanup status (2026-10-10)

The shipped width table and launch plans are fixed. Runtime recipe overrides, lane-cap overrides,
legacy-plan selection and execution tuning setters have been removed. Historical measurements and
candidate comparisons below describe the development history; their old setters and benchmark
commands are no longer available. The numerical kernels and shipped defaults are preserved.

Correctness tests and both numerical oracles remain. `test_sm100_gpu.py` selects the oracle for each
width's shipped recipe; `test_recipe_v2_gpu.py` checks the four shipped v2 widths. The 1536/7168 tests
continue to check fused outputs, gradients, hazards and graph replay against the shipped v2 recipe.
Former forced-plan sweeps now exercise the actual batch-dependent plans and compare output/rstd
integer views or exact backward-oracle results. Numerical band-grouping tests retain their raw
`max_bands` argument because it demonstrates a rounding-schedule fact, independently of tuning.
Accuracy tolerances and GPU skip conditions are unchanged.

CPU cleanup validation compared 2,470 norm shape plans against the pre-cleanup default planner.
GPU execution remains paused: CPU compilation and test collection do not establish GPU numerical
conformance or performance. The test sources retain their CUDA checks for a future authorized run.


The runtime provider comprises `ops.py`, `integration.py`, `spec.py`, `_extension.py`, and every `csrc` build input. `native_rmsnorm_memo.py` is installed through `runtimes/trainer_installs.py` and remains runtime code.

Both norms and MHC extensions compiled in the isolated CPU environment; their combined CPU suite
passed 25 checks, including MHC SASS gates.

## Numerical contract

**sm100 recipe v1 is bit-identical to sm90 recipe v1.** DTIR fixes RMSNorm's numerical identity as
the fold over hidden channels -- leaf map, in-leaf order, tree, operand orientation, fp32
accumulation with no FMA, one epilogue -- as a function of width and dtype *alone* (docs/dtir.md
section 6). Unlike a GEMM, where tcgen05's 32-wide k-step genuinely reorders the accumulation
history relative to wgmma's 16-wide one, a row-wise reduction never touches a tensor core: it reads
bf16, does scalar fp32 adds/muls/rsqrt, and writes bf16. Nothing about Blackwell's k-step, TMEM or
cluster structure is on that path, so there is one recipe, not two. Concretely:

* `csrc/common.cuh`'s lane map and loads, and the ordered chains in `csrc/fwd.cuh` / `csrc/bwd.cuh`,
  are the same program as `norms_sm90`'s -- same lane map, same ordered fp32 chain
  (`add.rn(acc, mul.rn(v, v))`, never an FMA), same descending-XOR butterfly, same
  `frsqrt_rn(add.rn(div.rn(ssq, N), eps))`, same `y = rnd_bf16(mul.rn(mul.rn(v, rstd), g))`, same
  fused-add and gated-out-norm epilogues. `reference.py` does not restate the recipe; it re-exports
  `norms_sm90.reference` so one executable statement is checked bit for bit against both compiled
  kernels (`norms_sm100/tests/test_sm100.py` and `norms_sm90/tests/test_sm90.py`).
* The csrc is **no longer byte-identical** to `norms_sm90`'s, and deliberately so: `csrc/plan.h`'s
  execution plan is Blackwell's own (below), `csrc/fwd.cuh` and `csrc/bwd.cuh` carry the register
  strategies that plan selects between, `csrc/launch_bwd.cu` carries two dW-fold kernels instead of
  one, `csrc/common.cuh` gains `prefetch_l2`, and `row_fold`'s staging buffer is double-buffered to
  close an inherited race (see "Fixed along the way"). None of that is arithmetic: the battery holds
  every one of those choices to the shipped plan's bits, at every production width.
* **Do sm100's bits equal sm90's?** Not checked by running sm90's cubin on the B200 -- `sm_90a` code
  does not execute on `sm_100a` hardware, the two `code=sm_Na` targets being mutually exclusive.
  Checked the way DTIR's fold-is-architecture-neutral claim implies: both packages are held to the
  *same* `reference.py` module bit for bit, on their own hardware, by identically named tests.
  Transitively, sm100's bits equal the reference's and sm90's equal the same reference's, so they
  equal each other, without ever running both binaries on one device.
* Impl ids are `sm100_rms_v1` / `sm100_gated_v1` (never `sm90_rms_v1` / `sm90_gated_v1`: the recipe
  id is a different name on a different arch even when the bits agree, per docs/sm100-bringup.md
  section 3). `RECIPE_VERSION = 1` on both packages names the same rounding schedule.

### Recipe v2 is a second declared recipe, not a change to v1

Nothing above moved. `sm100_rms_v1` still means exactly what it meant, `reference.py` still
re-exports `norms_sm90.reference`, and `tests/test_sm100.py` still holds the kernels to it at every
production width -- it now pins v1 explicitly instead of following the default table. What is new is
a **second** entry in `spec.py`: `sm100_rms_v2`, `RECIPE_VERSION_V2 = 2`, with its own executable
statement in `reference_v2.py` and its own copy of the whole battery in `tests/test_recipe_v2.py`.
The two are selectable together (`ops.set_recipe`), the default is a function of WIDTH alone, and
`tests/test_sm100.py::test_every_width_is_covered_by_its_own_battery` refuses to let a width ship a
version neither battery gates.

v2 changes one thing about the fold and reuses everything else:

| | v1 | v2 |
|---|---|---|
| lanes L | 32 for every `N % 256 == 0` | largest power of two dividing `N/8`, capped at 128 |
| chunks K | `N/256` | `N/(8L)` |
| lane's leaf map | `c(k,j) = k*8L + 8l + j` | the same expression at the new L |
| in-leaf order | k-major, j-minor, `add.rn(acc, mul.rn(v,v))` | the same |
| cross-lane tree | descending-XOR butterfly over L lanes | the same, over the new L |
| rstd, epilogue, gated, fused-add | | all the same |

So v2 is not a different program; it is the same program at a different width-to-lane ratio, which
is precisely a *rounding schedule* change and precisely why it needs a version bump rather than a
plan flag. Above 32 lanes the butterfly's top stages cross warp boundaries and cannot be shuffles;
`csrc/common.cuh::wide_fold` stages them through `__shared__ float[L]` in one round trip and the
comment there derives why the staged form computes the plain descending-XOR tree's value exactly.
`tests/test_recipe_v2.py::test_forward_execution_plans_are_bitwise_identical_v2` is what holds it
to that at every CTA width and register strategy.

**How big is the change?** Smaller than "a new recipe" sounds, and the tests say so in numbers
rather than in adjectives. On 4096 rows at seed 50, v1's and v2's `rstd` differ on 168/4096 rows at
N=512, 896 at N=2048, 2312 at N=4096 and 3418 at N=5120 -- but the bf16 epilogue absorbs nearly all
of a 1-ulp fp32 difference, so `y` differs on 0, 37, 164 and 351 elements out of 2.1M-21M. At N=512
a bf16 output comparison would have reported the two recipes as identical, which is why
`test_v2_really_is_a_different_rounding_schedule` makes its claim on `rstd`, the fold itself.

**What v2 does NOT touch.** `bwd_lanes`, `bwd_bands` and the dW fold order are unchanged, so the
backward keeps v1's dot-product tree and v1's band grouping; what a v2 forward hands the backward is
a different `rstd`, which is an input to it and not part of its tree
(`test_backward_under_v2_matches_float64` re-checks the gradient against float64 with a v2 forward in
front of it). The gated out-norm has no v2 at all: its production width is the GDN value head, 128,
where v2's rule returns v1's own `(16, 1)`, so `sm100_gated_v1` names one program and
`launch_gated_fwd` calls `fwd_lanes`, not `fwd_lanes_active`, on purpose.

### What is numerical and what is not

This line moved during the SM100 retune, and the earlier reading of it was wrong. The corrected
division, which `csrc/plan.h` now states at each function and the battery now enforces:

| `plan.h` | numerical? | why |
|---|---|---|
| `fwd_lanes`, `bwd_lanes`, `fwd_supported` | **yes** | L and K are the leaf map and the in-leaf order. A function of N alone. |
| `fwd_lanes_v2`, `fwd_v2_lmax`, `fwd_recipe_default`, `Recipe::force` | **yes** | Recipe v2's lane rule, its deployment-fixed cap, the per-width default, and the override the battery selects a version with. Kept OUT of `Tune` for exactly this reason: everything in `Tune` is a knob the autotuner may sweep freely and these are not. |
| `bwd_bands` (band count and `iters`) | **yes, for dW** | A band is one fp32 accumulator over a contiguous run of rows. Change the count and the same rows land in different accumulators, so the same sums round differently. |
| the backward's 128-thread CTA | **yes, for dW** | It sets `RPI = 128 / L`, i.e. which rows of one CTA share an accumulator, and the order the `RPI` groups merge in. |
| `fold_dw_bands`' visiting order (ascending band, one accumulator per column) | **yes** | This is what makes dW independent of CTA arrival order. |
| `fwd_plan` (CTA width, register strategy) | no | Where a row's values live between the fold and the epilogue, and when the weight row's load is issued. |
| `bwd_var` (carry `xh`/`gy`, or recompute them) | no | Same values, same order, different place. |
| the fold's staging (columns per thread, staged depth, registers or shared memory, CTA width) | no | How the operands arrive, not what order they are added in. |
| `bwd_var`'s `BWD_RING` and its 4096-row threshold | no | The same bytes, split by the same `split8`, consumed by the same chain in the same order -- only the route from L2 to the register changes. |
| `wide_fold`'s one-round-trip staging of the butterfly's cross-warp stages | no | It evaluates the declared descending-XOR tree, not a different one; `common.cuh` derives the identity and the battery holds it. |

The previous round's README claimed dW was bit-invariant to the band count and cited
`test_backward_plan_does_not_change_correctness` (bands in {1, 4, 64, 4096}) for it. That test is a
**float64 tolerance** check, not a bit check, and `norms_sm90/README.md` says the opposite in as many
words: *"this does not promise gradient equality across different shapes or band overrides."*
`tests/test_sm100.py::test_band_plan_is_numerical` now states the fact -- one accumulator over 3000
rows and 64 accumulators folded in ascending order do **not** agree bit for bit, while each is
repeatable for its own shape -- so the mistake cannot be made again silently. `bwd_bands` and the
128-thread backward CTA are therefore held byte-for-byte at the sm90 values, and everything gained on
the backward below was gained without touching them.
## Determinism relations gated

`tests/` as a whole: **219 passed, 0 failed, 0 skipped** on a leased B200 (round 3;
`contaminated: false`) -- round 2's 212 plus the seven new
`test_fused_add_forward_execution_plans_are_bitwise_identical[n=...]` cases, one per production
width, which are the gate for round 3's one forward change. By module: `test_contract_cpu.py` 10
(no GPU), `test_sm100.py` 92, `test_recipe_v2.py` 115, `test_integration_gpu.py` 2. Every relation
the assignment names is covered for **both** recipes; `tests/README.md` is the claim-to-test map.

| Relation (round 3) | Test | Result |
|---|---|---|
| the FUSED residual-add forward's execution plan is free too: every (CTA width, register strategy) the tuner may pick gives the same `y`, **`h`** and `rstd` bits, at every production width -- the gate for making `VAR_PREFETCH` reachable for that form | `test_fused_add_forward_execution_plans_are_bitwise_identical[n=...]` | pass (7 widths) |

**Recipe v2 is gated by the whole battery, not by a conformance check.** `test_recipe_v2.py` is not
a spot check bolted onto v1's suite -- it re-states every relation against `reference_v2`, because
nothing about v1's gating transfers to a different rounding schedule by argument:

| Relation | Test | Result |
|---|---|---|
| the kernels reproduce v2's executable statement, bit for bit, at every lane cap the package instantiates (all seven L > 32 pairs) and both gamma conventions | `test_matches_the_declared_recipe_v2[n=..., lmax=...]` | pass |
| ... and for the fused residual-add form, whose `h` is still torch's own bf16 add and whose `y` is still `rms_norm(h)` | `test_matches_the_declared_recipe_v2_add` | pass |
| the C++ lane rule and the reference's restatement of it are one rule; L is a power of two so the butterfly is balanced | `test_the_lane_rule_matches_the_reference` | pass |
| a row's bits never depend on its batchmates, its position or the batch size | `test_batch_invariance_v2`, `test_decode_prefill_trainer_parity_v2` | pass |
| padding rows -- whole extra CTAs under v2 -- are inert, including NaN, inf and signed-zero fill | `test_null_lanes_and_padding_are_inert_v2` | pass |
| repeat launches and CUDA-graph capture/replay are bit-identical, including over changed data | `test_repeat_launches_are_bitwise_v2`, `test_graph_replay_is_bitwise_v2` | pass |
| strided row views, misaligned storage, fp32 weights, reshaped inputs, the empty batch | `test_split_view_rows_match_contiguous_v2` and four more | pass |
| every (CTA width, register strategy) the tuner may pick gives the same `y` and `rstd` bits, at every lane cap -- which is also what holds `wide_fold`'s staged butterfly to the plain descending-XOR one | `test_forward_execution_plans_are_bitwise_identical_v2` | pass |
| v2 really is a different rounding schedule (stated on `rstd`, with the row counts) | `test_v2_really_is_a_different_rounding_schedule` | pass |
| where the two lane tables agree, the two versions are one program bit for bit | `test_where_the_tables_agree_the_two_versions_are_one_program` | pass |
| the default is a function of WIDTH and not of T | `test_the_default_is_per_width_and_never_per_batch` | pass |
| no width ships a version neither battery gates | `test_sm100.py::test_every_width_is_covered_by_its_own_battery` | pass |
| the backward is still correct against float64 with a v2 forward in front of it, and dW is still bit-repeatable | `test_backward_under_v2_matches_float64`, `test_weight_gradient_is_bitwise_repeatable_under_v2` | pass |
| both impl ids are declared at every RMS op, each with its own version, neither with a twin class | `test_contract_cpu.py::test_both_forward_recipes_are_declared_at_every_rms_op` and two more | pass |

`test_sm100.py` now pins recipe v1 with an autouse fixture rather than following the default table,
so it remains v1's battery at all seven widths including the two that ship v2.

The three relations that make an execution plan tunable at all, from the previous round, still hold
-- and `test_backward_execution_plans_are_bitwise_identical` now sweeps `bwd_var` over
`{-1, 0, 1, 2}`, so the `cp.async` row ring is held to `BWD_KEEP`'s `dx` and `dW` bits at every
width:

| Relation | Test | Result |
|---|---|---|
| the forward execution plan is free: every (CTA width, register strategy) the tuner may pick -- 35 combinations, all four variants at five CTA widths -- gives the same `y` and `rstd` bits, at every production width | `test_forward_execution_plans_are_bitwise_identical[n=...]` | pass |
| the backward's bit-neutral plan is free: every (`bwd_var`, fold staging, columns per thread, staged depth, CTA width) gives the same `dx` and `dW` bits | `test_backward_execution_plans_are_bitwise_identical[n=...]` | pass |
| the band count is **not** free: one accumulator over 3000 rows and 64 accumulators folded in ascending order do not agree bit for bit, while each is repeatable for its own shape | `test_band_plan_is_numerical` | pass |

**The fixed dW tree, restated correctly.** Each of `bands` CTAs owns a disjoint, contiguous slice of
rows and accumulates its own complete `[N]` fp32 partial (`csrc/bwd.cuh`); `launch_bwd.cu` then sums
the `bands` partials into the final `dW` **in ascending band order, one independent `add.rn`
accumulator per column**. That order is what makes dW independent of CTA arrival order, and it is
invariant to how the partials are fetched -- which is why the fold's staging could be retuned. It does
**not** make the band COUNT free: the count decides which rows share an accumulator. Both facts are
now tests.

## Fixed along the way: a race in the backward's cross-warp fold

`csrc/bwd.cuh::row_fold<L>` for L = 64 or 128 (the N % 1024 == 0 widths) stages the four warps'
partial dot products through `__shared__ float sh[128]`: write, `__syncthreads()`, then read
`sh[t^64]`, `sh[t^32]`, `sh[t^96]`. There was **no barrier after those reads**, so on the next band
iteration a warp that had finished its dx epilogue could overwrite `sh[t]` while a slower warp was
still reading iteration `it`'s value -- a WAR race across warps, inherited from `norms_sm90` and
present in `gated_bwd` too. It does not fire in practice (the slow warp's read is the instruction
after the barrier while the fast warp needs ~1-2 us of epilogue to reach the store; 60 launches at
`iters` = 12, 16 and 16 produced bit-identical `dx` every time), which is why the existing
repeat-launch tests never caught it -- and why it would have surfaced as nondeterministic `dx` under
different scheduling rather than as a wrong answer.

Fixed by double-buffering on the iteration parity (`__shared__ float sh[2][128]`, indexed `it & 1`):
iteration `it+2` cannot write buffer `it & 1` until every warp has passed iteration `it+1`'s barrier,
which in program order is after its own iteration-`it` reads. 512 bytes of shared memory, no extra
barrier, no rounding touched. An independent review (a Fable reviewer given the per-cell profile)
confirmed the race from the source and recommended the same fix.

## A finding for the `norms_sm90` owner: the WAR race is still there

The race the section above describes was **inherited**, and `norms_sm90` was not edited -- this
package's brief is its own directory. Reported here precisely so the sm90 owner can act on it. It is
not a wrong answer today and it is not urgent; it is a latent source of nondeterministic `dx`, which
is the one class of bug that package exists to exclude.

**Where.** `isoexec/ops/norms/norms_sm90/csrc/bwd.cuh`, `row_fold<L>`, lines 17-31:

```cpp
template <int L> __device__ __forceinline__ float row_fold(float acc) {
  if constexpr (L <= 32) {
    return warp_fold(acc, L);
  } else {
    __shared__ float sh[128];        // <-- ONE buffer
    int t = threadIdx.x;
    sh[t] = acc;
    __syncthreads();                 // <-- the only barrier: between the write and the reads
    if constexpr (L == 64)
      acc = __fadd_rn(sh[t], sh[t ^ 32]);
    else
      acc = __fadd_rn(__fadd_rn(sh[t], sh[t ^ 64]), __fadd_rn(sh[t ^ 32], sh[t ^ 96]));
    return warp_fold(acc, 32);       // <-- no barrier after the reads
  }
}
```

**Callers.** `rms_bwd`'s `step` at line 91 and `gated_bwd`'s `step` at line 211, both inside
`for (int it = 0; it < iters; ++it) step(it);` (lines 109-110 and 229-230). The race needs
`iters > 1`, which `bwd_bands` produces routinely.

**The race.** There is no barrier between a warp's reads of `sh[t ^ 64]` / `sh[t ^ 32]` /
`sh[t ^ 96]` and the *next* iteration's `sh[t] = acc`. A warp that has finished iteration `it`'s dx
epilogue can re-enter `row_fold` and overwrite `sh[t]` while a slower warp of the same CTA is still
reading iteration `it`'s value out of it. Write-after-read across warps, and the value it would
corrupt is the dot product that `dx` is computed from.

**Reachability.** Only `L = 128` is instantiated (`BWD_WIDTHS` lists L = 128, 32 and 16, so
`row_fold<64>` is dead code), i.e. only the `N % 1024 == 0` widths -- 1024, 2048, 3072, 4096, 5120,
6144, 8192, which is every decoder hidden width sm90 serves. It does not fire in practice: the slow
warp's read is the instruction after the barrier's exit while the fast warp needs a whole dx
epilogue to reach the next store, and 60 launches at `iters` = 12, 16 and 16 gave bit-identical
`dx` every time. That is why no repeat-launch test caught it, and it is also why it would surface
as *nondeterministic* `dx` under different scheduling rather than as a wrong answer.

**The fix**, which this package applied and which the same independent review recommended
independently: double-buffer on the iteration parity. `__shared__ float sh[2][128]`, pass the
iteration index in, index `sh[it & 1]`. Iteration `it+2` cannot write buffer `it & 1` until every
warp has passed iteration `it+1`'s barrier, which in program order is after its own iteration-`it`
reads. 512 bytes of shared memory, no extra barrier, no rounding point touched -- see
`norms_sm100/csrc/bwd.cuh::row_fold` for the exact diff, including the call-site change from
`row_fold<L>(acc)` to `row_fold<L>(acc, it)`. `gated_bwd` needs the identical change.

## Development decisions

Width-specific execution plans are fixed in `csrc/plan.h`; v2 is a separate numerical recipe rather than an invisible change to v1. Backward cross-warp folds need an explicit WAR-safe handoff; the earlier race and its correction are covered by the retained tests. Historical autotune and timing sweeps were removed after their selected plans were encoded in the runtime sources.
