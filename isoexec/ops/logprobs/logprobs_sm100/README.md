> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# Blackwell logprobs kernel (`logprobs_sm100`)

CUDA C++ for SM100 (B200): the engine's full-row fp32 log-softmax and the trainer's sampled-token
logprob with a fast VJP, TP-sharded across `logprobs.log_softmax`'s vocabulary.

**Two declared recipes.** `sm100_online_leaf8_v1` is the same numerical program as `logprobs_sm90`'s --
same API, same bits, only the compilation target differs. `sm100_twopass_leaf8_v2` (round 3) keeps every
tree in that program and replaces only the leaf state's data-dependent online normalizer with an exact
max pass followed by a branchless sum. It is a different rounding schedule over the same terms, so it is
a version bump with its own impl id and its own battery -- never a silent change to v1 -- and it is what
closes the six bf16 bar rows round 2 recorded as unrecoverable by any execution change.

```python
from isoexec.ops.logprobs import logprobs_sm100 as lp

lp.select_recipe(dtype=torch.bfloat16, vocab=151680)   # deployment configuration: pins v2 here
full = lp.full_logprobs(logits_fp32_NV, temperature=temp_tensor)          # engine, [N, V] fp32
lps  = lp.sampled_logprobs(shard, target, vocab_start_index=r * V_local, group=tp_group)  # trainer, autograd
lp.full_logprobs(x, recipe=1)                          # either recipe, explicitly, at any call
```

## Numerical contract

**sm100 recipe v1 is bit-identical to sm90 recipe v1.** This op is a row-wise fixed tree over
scalar fp32 arithmetic -- a per-lane online normalizer, an ascending 256-lane merge, a
double-precision 8-leaf tree -- with no tensor-core step anywhere in it. Unlike a GEMM, where
tcgen05's 32-wide k-step genuinely reorders the accumulation history relative to wgmma's 16-wide
one, nothing here ever enters a tensor core, so there is nothing for Blackwell to reorder. Restated
from `logprobs_sm90/README.md` (arithmetic version 1), because it is the same statement for both
architectures:

1. `V % 64 == 0`. The row is `G = 8` contiguous leaves of `L = V/8` columns; a TP rank owns `8/tp`
   whole leaves.
2. A leaf is cut into 8-column strips; strip `q` belongs to lane `q % 256`. Each lane runs an fp32
   online normalizer over its strips ascending, columns ascending: `v > m: s = s*expf(m-v) + 1, m =
   v`; `v != -inf: s = s + expf(v-m)`. `add.rn/sub.rn/mul.rn`, CUDA libdevice `expf`, no FMA, no FTZ.
3. Leaf state: `M_g = max m_l` (exact; NaN never wins), `S_g` = ascending fp32 chain over the 256
   lanes of `s_l * expf(m_l - M_g)`; a lane with `m_l = -inf, s_l = +0` is absent (+0).
4. Row merge in double: `M = max M_g`, `w_g = S_g * exp(M_g - M)` (+0 for an empty leaf, NaN for a
   leaf of NaNs), tree `((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7))`, `logS = log(w)` (NaN if `M = -inf`),
   `L32 = RN32(logS)`.
5. `logprob = (v - M) - L32` in fp32, for every column (full row) and the sampled column (trainer).
6. Temperature: `v = __fdiv_rn(x, t)`, bitwise equal to ATen's true divide by an fp32 tensor.

TP: ranks all-gather their leaf states (bytes only) and the sampled raw logit is summed with `-0.0`
fills on non-owners (exact). No max all-reduce, no cross-rank float reduction. Backward:
`dx = g*(onehot - exp(x - lse))`, `lse = M + logS` (double) saved from the forward; no bitwise
contract on the backward, on either architecture.

### Recipe v2 (`sm100_twopass_leaf8_v2`, arithmetic version 2)

Steps 1, 3, 4, 5 and 6 above, and the TP and backward paragraphs, are **v2's steps verbatim** -- the
same source text, in the same order, in the same two translation units
(`tests/test_recipe_v2_source_cpu.py` checks exactly that: everything from the row merge to the end of
the file is byte-identical between `csrc/logprobs.cu` and `csrc/logprobs_v2.cu` once the namespace name
is normalized, and so is everything above the leaf state). Only step 2 changes, and it splits in two:

2a. **Pass 1, the exact maximum.** A leaf is cut into 8-column strips exactly as in v1; strip `q`
    belongs to lane `q % 256`. Each lane folds the 8 values of a strip with `fmaxf` -- IEEE-754
    `maxNum`: a NaN operand never wins, and `max(+0, -0) = +0` -- by the balanced pairwise tree, then
    folds that into its running maximum, strips ascending. `m_l` is therefore the maximum of the
    non-NaN values the lane owns, and `M_g = max_l m_l` over the 256 lanes ascending, by v1's own
    chain. A maximum is exact and `maxNum` is associative and commutative with NaN as its identity, so
    the fold order cannot move a bit -- and the battery pins it rather than arguing it:
    **v2's `M_g` equals v1's `M_g` bit for bit**, on random rows, adversarially sorted rows, with and
    without temperature, at every production vocabulary, and on every hazard row.
2b. **The frame, then pass 2's sum.** `F = (M_g == -inf) ? +0 : M_g` -- the ONE data-dependent choice
    in the kernel, made once per leaf instead of once per column. Then `s_l = sum of expf(v - F)` over
    the same columns in the same ascending order, `add.rn`, libdevice `expf`, no FMA, no FTZ, **no
    predicate and no branch**; and `S_g` = the ascending fp32 chain over the 256 lanes of `s_l`, v1's
    lane tree with v1's per-lane rescale `s_l * expf(m_l - M_g)` gone, because every lane already
    summed in the leaf's own frame.

**How that differs from v1, exactly.** Both compute `S_g` as a sum of the same `L` terms
`exp(v - M_g)` over the same lane/strip ownership in the same ascending order, folded by the same
256-lane chain and merged by the same double-precision 8-leaf tree. What vanishes is v1's
rescale-on-new-maximum: at every column that raised the running maximum, v1 multiplies the partial sum
by `expf(m - v)` and rounds, so v1's `S_g` carries one extra fp32 rounding per new maximum along a lane
(up to `L/256` of them on an ascending row) and v2's carries none. Those factors are not exact powers of
two, so they are genuine roundings and not a reassociation: **v2 is a different numerical program, and
that is the whole content of the version bump.** Measured consequence: v2 is the more accurate of the
two against float64 (numbers under "Recipe v1 vs v2"), and the two disagree in bits, which the battery
asserts so that a cosmetic rename could never pass as a new recipe.

**Why the frame is the LEAF's maximum and not the row's.** A single global `exp(v - M)` pass would be
the textbook two-pass softmax, and it is not available here: `M` is a property of the whole row, a TP
rank owns only `8/tp` leaves, and publishing a row-global `M` would require a **max all-reduce across
ranks** -- which docs/dtir.md section 7 and this op's contract forbid ("ranks all-gather (max, sum)
pairs, never a cross-rank float reduction"). Keeping the frame per leaf is what lets v2 inherit v1's TP
path unchanged: the same `(M_g, S_g)` bytes are all-gathered and the same double merge composes them
into the exact row maximum. It is also why v2's absent-leaf and NaN answers are v1's: an all--inf leaf
gets `F = +0`, `expf(-inf - +0) = +0`, so `S_g = +0` and the merge treats the leaf as absent; a leaf
holding NaNs and -inf only gets `M_g = -inf` and `expf(NaN - +0) = NaN`, so `S_g = NaN` -- which is the
`m == -inf, v == NaN` hazard row, the row that killed round 2's cheap branchless rewrite of v1, and v2
gets it right without a guard.

**The one place v2's maximum can differ from v1's**, and it reaches no output bit: a leaf whose maximum
is attained by both `+0` and `-0`. v1's `v > m` keeps the first-seen sign; v2's `fmaxf` returns `+0`.
Such a tie means at least two columns sit at the maximum, so `S >= 2` and `L32 = RN32(log S) != 0`, and
`(±0 - M) - L32` is the same fp32 number either way -- witnessed in
`test_logprobs_sm100_v2_gpu.py::test_signed_zero_max_tie_is_the_one_documented_difference_in_the_max`
(leaf maxima differ in the sign of zero, zero output bits differ).

**v2 makes no cross-architecture claim.** `logprobs_sm90` has no version-2 recipe, so nothing about v2
is asserted to equal sm90 bits; the "sm100 bits equal sm90 bits" argument below is about v1 and stays
exactly as it was, which is the reason v1's `csrc/logprobs.cu` and `csrc/bindings.cpp` were not touched
(v2 is a second translation unit behind a second extension -- see `_extension_v2.py`). The arguments
that DO carry over unchanged are the two that make the claim architecture-independent in the first
place: `add.rn`/`sub.rn`/`mul.rn` are hardware IEEE-754 round-to-nearest, and `expf`/`exp`/`log`/`fmaxf`
are specified library/PTX operations compiled with `--ftz=false` and no `--use_fast_math`. So a future
`logprobs_sm90` v2 built from the same source would be bit-identical to this one by the same argument --
but that kernel does not exist, and until it does, **a deployment that pins v2 must pin it on both
architectures or not at all.** The default rule below is stated per `(dtype, vocab)` for that reason as
well: it is a deployment decision, made once, not a per-call one.

**This cannot be checked by running the sm90 cubin on a B200.** `sm_90a` code is architecture-specific
and does not execute on `sm_100a` hardware -- the two `code=sm_Na` targets are mutually exclusive,
and there is no forward-compatibility path for the `a`-suffixed variants. So "sm100 bits equal sm90
bits" is argued rather than measured directly against the other cubin, from two facts: (a) `csrc/
logprobs.cu` is byte-identical arithmetic to `logprobs_sm90/csrc/logprobs.cu` -- only the namespace
name, the top comment and the `TORCH_CHECK` message prefixes differ, and `tests/test_contract_cpu.py`
pins the three geometry constants (`LEAVES`, `STRIP`, `LANES`) equal to `logprobs_sm90`'s as a CPU
check that survives without a GPU; (b) the only floating-point primitives in it -- `add.rn`/`sub.rn`/
`mul.rn` (hardware, IEEE-754 round-to-nearest by definition) and the non-fast-math `expf`/`exp`/`log`
library routines (`--ftz=false`, no `--use_fast_math`) -- are specified to be architecture-independent.
Corroborating evidence, not a substitute for (a)+(b), from the GPU battery run on a leased B200
(`GPU-e8754e6d-624e-e1d0-595a-f9444588960a`; `tests/test_logprobs_sm100_gpu.py`, 9/9 pass):

* Accuracy vs float64 (random rows, temperature, adversarially sorted rows that rescale the
  normalizer at every column), at V in {64, 4096, 151680}: max\|err\| 1.9e-6 / 3.7e-6 / 3.8e-6 --
  the SAME order of magnitude `logprobs_sm90`'s own battery reports for the same shapes (1e-5
  bound), from the identical arithmetic.
* Backward vs float64 autograd: rel err 2.7e-8 (fp32, V=4096), 3.9e-8 (fp32, V=151680), 1.1e-3
  (bf16, V=4096) -- again the sm90 battery's own tolerances.
* Every bit-equality relation holds exactly on sm100: row/batch/view invariance (N=1..513,
  strided/3-D views, bf16 == widened fp32), TP shard invariance (tp in {2,4,8} across all three
  production vocabularies, a masked leaf, an invalid target), hazards (-inf masks/empty leaves,
  ties, subnormals, NaN/+inf/all-\-inf rows, 1e4 spreads, signed zeros -- every hazard row still
  row-invariant bit for bit), CUDA graph replay == eager under changing logits AND temperature,
  10/10 repeat-launch bit equality, degenerate zero-row forward+autograd.

Together with (a)+(b) this is as strong a statement as this machine can produce: the SAME source,
the SAME architecture-independent primitives, and every measurable consequence (accuracy bound,
determinism relation) landing at the SAME numbers `logprobs_sm90` reports for its own battery.
## Design

**What's Hopper-specific and was NOT copied**, per the assignment: nothing, because there is nothing
architecture-specific in a scalar row-wise reduction to begin with -- no wgmma/tcgen05, no TMA, no
TMEM, no cluster. The two kernels differ only in `-gencode=arch=compute_100a,code=sm_100a` versus
`compute_90a,code=sm_90a`; the launch shape is identical on both: `grid(rows, G)` x block `LANES =
256` for `leaf_state`/`leaf_state_split`, `grid((rows+31)/32, 32)` block `32` for `merge_rows`, and
`grid(rows, G)` x block `256` for `write_rows`/`merge_write_rows`/`grad_rows`.

This op is memory-bandwidth-bound, not occupancy-bound, at essentially every production shape: the
full-row path reads `V` bf16/fp32 logits and writes `V` fp32 outputs per row, the `pack8` vector load
is already a 128-bit access (the architecture-portable maximum CUDA offers), and `rows * G` CTAs of
256 threads each cover B200's 148 SMs comfortably once `rows` is more than a handful. The one shape
where this breaks down is `rows = 1`: only `G = 8` CTAs launch for the leaf-state/write kernels,
which underutilizes 148 SMs badly -- but the SAME underutilization exists on `logprobs_sm90` at
H100's 132 SMs (8 CTAs is 8 CTAs on either chip), so it is not something Blackwell uniquely suffers
from or that a Blackwell-specific launch change would fix without changing the reduction itself (see
"Rejected variants").

The measurement bears that out for the FULL-ROW path: at `rows = 4096` it reaches **3.04 TB/s** (bf16
in, fp32 out) and **3.81 TB/s** (fp32 in and out) of counted traffic, the highest achieved bandwidth of
any of the four providers at every full-row point, while at `rows = 1` it is latency-bound and the
absolute time barely moves between `rows = 1` and `rows = 32` (16.5 -> 22.2us at V=151680).

It is **not** true of the sampled path at bf16, and that turned out to be the one real finding of round
2's performance work. There the kernel writes one value per row instead of `V`, so there is far less
traffic to be bound by, and `leaf_state` takes the SAME time at bf16 as at fp32 (within 3%) while
reading half the bytes -- it is bound by per-element instruction throughput, not bandwidth. That is
what costs the six bar rows against vLLM's fused kernel, and the cost is the recipe's own
data-dependent rescale, measured in the SASS; see "The production bar" for the numbers and
"Rejected variants" for the two execution-only fixes that were analysed and rejected on that evidence.

**The one execution change round 2 made** is in the Python wrapper, not the kernel: the world-1
sampled forward used to launch ten elementwise ATen kernels to build the validity/shard masks, and
now launches none. `merge_rows` bounds-checks `target` itself, and `grad_rows` already treats any
out-of-range `local_target` as contributing no one-hot term, so the raw `t` is *identical* to
`where(valid, t, -1)` there -- see `ops.py`'s `_sampled_forward` docstring for the integer argument,
and `tests/test_logprobs_sm100_gpu.py::test_round2_sampled_wrapper_is_bit_identical_to_the_round1_wrapper`
for the forward-and-backward bit-equality gate against the round-1 shape (which is still what
`logprobs_sm90/ops.py` runs). Measured A/B in one rotation, V=151680 bf16, grad path, all three
shapes bit-identical in the forward:

| wrapper shape | ATen+kernel launches | kernel sum, rows=1 | wall, rows=1 | wall, rows=32 | wall, rows=512 |
|---|---|---|---|---|---|
| round 1: ten masks, `lse` always | 12 | 30.67us | 96.04us | 149.23us | 189.33us |
| intermediate: three masks (`clamp`/`eq`/`where`), `lse` only for a VJP | 6 | 20.45us | 82.99us | 112.51us | 117.28us |
| **round 2: no masks, `t` saved raw** | **2** | **14.30us** | **39.56us** | **66.62us** | **90.27us** |

`sampled_logprobs` additionally skips `autograd.Function.apply` entirely when no input requires grad
(the engine/eval path): the same two kernels on the same inputs, so the same bits, and `apply` would
have returned an equally graph-free tensor. That is the gap between the `ours` and `ours_grad`
columns below (~11-14us of host time at small `rows`).
## Determinism relations gated

Round 3 re-ran every relation below on a leased B200 (`GPU-e56ad157-72b3-2e86-4cd9-5769dc1f229c`) for
**both** recipes: `tests/test_logprobs_sm100_gpu.py` **9/9** with recipe v1 (identical printed numbers to
round 2 -- 1.9e-6 / 3.7e-6 / 3.8e-6 accuracy, 2.7e-8 / 3.9e-8 / 1.1e-3 backward -- which is the
regression check on round 3's one change to that file, making its `_ext()` read the recipe pin), and
`tests/test_logprobs_sm100_v2_gpu.py` **9/9** with recipe v2, whose first test is literally those same
nine relations run through v2. See "Recipe v1 vs v2" for v2's own relations and their numbers.
Independently re-verified finishing this round: the WHOLE package battery
(`pytest isoexec/ops/logprobs/logprobs_sm100/tests -q` under a fresh lease) is **64/64 passed** --
9 in `test_logprobs_sm100_gpu.py` (v1), 9 in `test_logprobs_sm100_v2_gpu.py` (v2), 8 in
`test_full_distribution_gpu.py`, 6 in `test_recipe_v2_source_cpu.py`, the rest CPU -- and the three
float64-accuracy/backward tests were re-run a second time with `-s` for the exact numbers now
reported under "Recipe v1 vs v2" (`GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455` for the full battery,
`GPU-e56ad157-72b3-2e86-4cd9-5769dc1f229c` for the accuracy re-run).

The relations as originally gated (round 1, recipe v1) were run on
`GPU-e8754e6d-624e-e1d0-595a-f9444588960a`; the whole package's `tests/` is **46 passed** (`pytest isoexec/ops/logprobs/logprobs_sm100/tests -q` under a lease; 9 GPU
tests in `test_logprobs_sm100_gpu.py`, 8 in `test_full_distribution_gpu.py`, the rest CPU), and
`isoexec/ops/logprobs/tests/logprobs_head_biteq_gpu.py --negative-controls --vendor` PASS (1744
shared-row comparisons, 0 differing elements -- the row-select twin class's sm100 half; see
"Numerical contract" / spec.py docstring for why no new `TWIN_PROOFS` entry was needed). Every relation
below is unchanged from round 1: round 2 touched only execution.

- **Row/batch/view invariance**: PASS. A row's bits independent of batch size (N = 1..513), row
  position, strided/3-D views, and bf16 input widened exactly to the fp32 kernel's own bits;
  sampled == the gathered full row at every N.
- **TP shard invariance**: PASS. `tp` in {2, 4, 8}: per-rank leaf states + exact owner gather equal
  the world-1 sampled path equal the engine's full row, across all three production vocabularies
  (248320, 154880, 151680), a masked leaf, and an invalid target.
- **Temperature applied vs not**: PASS, as declared (`__fdiv_rn` by an fp32 tensor) -- exercised
  inside `test_accuracy_vs_float64` (temperature vs not) and `test_cuda_graph_and_no_host_sync`
  (a changing temperature tensor across graph replays).
- **Repeat launch**: PASS. 10/10 identical bits on identical input
  (`test_repeat_launch_and_graph_are_deterministic_across_processes_note`).
- **Graph vs eager**: PASS. CUDA graph replay reproduces eager bit-for-bit under changing logits
  AND a changing temperature tensor, across 3 trials; forward and backward both free of host syncs
  (`torch.cuda.set_sync_debug_mode("error")`).
- **Every vocabulary size and both dtypes**: PASS. V in {64, 4096, 151680, 154880, 248320}, bf16
  and fp32 logits, all row-invariant and all within the accuracy bound below.
- **Hazards**: PASS. -inf masks and empty leaves, all-tied rows, subnormal logits, NaN / +inf /
  all -inf rows, 1e4 spreads, 3e38 logits, signed zeros -- every hazard row still row-invariant
  bit for bit, and reversing the batch reproduces the same bits reversed.
- **Backward vs float64 autograd**: PASS within `logprobs_sm90`'s own tolerances (not a bitwise
  contract, per the recipe): 2.7e-8 (fp32, V=4096), 3.9e-8 (fp32, V=151680), 1.1e-3 (bf16, V=4096);
  shard-local VJP equals the corresponding slice of the full VJP.
- **Degenerate**: PASS. Zero rows (forward + autograd) return the right empty shape; an unsupported
  vocabulary (not a multiple of 64) is refused with `ValueError` before any kernel runs.
- **Round 2's wrapper change is bit-identical to round 1's, forward AND backward**: PASS
  (`test_round2_sampled_wrapper_is_bit_identical_to_the_round1_wrapper`). The round-1 mask shape -- ten
  elementwise launches, `lse` unconditional, an explicitly masked `local_t`, which is still exactly what
  `logprobs_sm90/ops.py` runs -- is spelled out in the test as the oracle, and both dtypes are compared
  on targets landing in every one of the eight leaves plus every out-of-range flavour (`-1`, `-7`,
  `vocab`, `vocab + 5`, `2 * vocab`). Bit-equal in both directions.
- **Recipe v2, every relation above**: PASS. `tests/test_logprobs_sm100_v2_gpu.py`'s first test pins
  `ops.RECIPE = 2` and calls `test_logprobs_sm100_gpu`'s own nine functions, so v2 is judged by v1's
  assertions on v1's shapes and v1's hazard rows -- accuracy vs float64, row/batch/view invariance,
  TP shard invariance at tp in {2, 4, 8} over all three production vocabularies, hazards (including the
  `m == -inf, v == NaN` row and the all--inf rows), graph replay vs eager under changing logits AND
  temperature, 10/10 repeat-bit equality, backward vs float64, degenerate shapes, and the round-2
  wrapper equality -- with no room for a weaker v2-flavoured copy.
- **Recipe v2's own relations**: PASS (same file). v2's leaf maximum == v1's bit for bit at V in
  {64, 4096, 151680, 154880, 248320} x {bf16, fp32}, on sorted rows, with temperature and on every
  hazard row; v2's `merge_rows`/`grad_rows` applied to v1's own leaf states == v1's bit for bit in `M`,
  `L32`, the double `lse`, the sampled logprob and `dx`; the two recipes DO differ (212 of 512 leaf sums
  at V=151680, max \|v1 - v2\| = 3.81e-6), so the version bump is not a rename; the `±0` max tie moves 8
  leaf maxima and **0 output bits**; the fused full row == the sampled path at the target under v2, with
  and without temperature; and `integration.IMPL` tracks `ops.RECIPE` while `DEFAULT_RECIPE_BY_CLASS`
  falls back to v1 off-table.
- **Recipe v2 changes the leaf state and nothing else**: PASS (`tests/test_recipe_v2_source_cpu.py`,
  CPU). Once the namespace tag is normalized, everything in `csrc/logprobs_v2.cu` from the row merge to
  the end of the file is byte-identical to `csrc/logprobs.cu`, and so is everything above the leaf state;
  v2's leaf-state body contains no conditional over a column value; and each extension compiles only its
  own recipe's sources, so v1's `csrc/logprobs.cu`/`csrc/bindings.cpp` -- this package's source-level
  sm90 bit-identity proof -- cannot acquire a v2 entry point.
- **The copied vendor kernels are the upstream text**: PASS
  (`tests/test_vendor_kernel_provenance_cpu.py`, CPU): each function is re-extracted from
  `/home/akj2/vllm` and `/home/akj2/sglang` with `ast` and compared byte for byte, and the copy is
  checked to import nothing but `torch` and `triton`.

## Runtime files and development decisions

`ops.py` uses both `_extension.py` and `_extension_v2.py`, with corresponding C++/CUDA sources. The second recipe is explicit; selecting it changes the numerical program. The fixed leaf-tree and two-pass frames are retained in source and tests. Historical benchmark, vendor-probe, and report scripts were removed.
