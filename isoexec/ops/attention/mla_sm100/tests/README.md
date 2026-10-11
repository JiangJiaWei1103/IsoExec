# mla_sm100 tests

## What gates what

| file | lane | what it proves |
|---|---|---|
| `test_contract_cpu.py` | CPU, no CUDA, no build | the recipe constants agree between Python and C++ (page 64, tile 64, row block 64, 576/512, the 520-float partial record -- 516 until round 4, when the row stride was made a multiple of 32 bytes), the mask and empty sentinels are the declared finite ones, the declared nvcc profile disables FMA contraction, the SEG table is a table over (h_q, max context) with every entry a multiple of the page and within the combine's tree bound, every execution override uses only keys the plan accepts, and the TMEM map constants the Blackwell schedule rests on are the ones `traits.h` encodes. |
| `test_conformance_gpu.py` | GPU, collected by pytest, skipped off SM100 | every relation of `mla_sm90/tests/_relations.py` against `mla_sm100`, plus this package's own `cuda_graph_sm100`, `combine_tree_widths` and (round 4) `saturated_decode_cut`, over h_q in {5, 10, 20}. |
| `conformance.py` | GPU, script battery | the same relations, each in its own process, with a JSON report. Exit 0 pass, **2 INCOMPLETE** (no SM100 device or the extension could not be built), anything else fail. |
| `../bench.py` | GPU, measurement | the sm100-bringup measurement policy against **both** production Blackwell MLA forwards: vLLM's CUTLASS SM100 MLA decode (`--providers ours,cutlass`) and FA4's `FlashAttentionMLAForwardSm100` (`,fa4`, run by `../fa4_baseline.py` in `.venv-fa4`). Not a gate. |
| `../fa4_baseline.py` | GPU, measurement, runs under `.venv-fa4` | the FA4 baseline in its own interpreter, because FA4 needs cutlass-dsl 4.5.3 against this package's 4.5.2. It prints one `@@{...}` line in the format `bench.py` parses. |

The relations come from the **sm90** package on purpose. They are written against the op's calling
convention and compare raw bits, so they are the specification of what an implementation of
`attention.core.mla`'s SEG-tree identity must satisfy, whichever architecture it runs on. An sm100
kernel that passes them proves the same claims about the same program under its own recipe id. A bit
difference against sm90 is expected and is not checked anywhere: wgmma's and tcgen05's fp32
accumulation histories differ, and DESIGN.md's "What changed from sm90" lists the two further
deliberate changes.

The two `op_*` relations (the autograd wrapper and its float64 gradient check) are excluded: the
backward stays the sm90 FA3-basis path, so there is no sm100 trainer op to drive. See DESIGN.md
"Backward".

## Hazards and the relations that exercise them

| hazard | relation |
|---|---|
| `nonfinite_unused_pages` -- NaN/Inf/garbage in cache slots past `seqused_k`, in unreferenced pages, and behind block-table padding must never reach the arithmetic. On Blackwell this is the *first* hazard the schedule moves: the out-of-bound V rows of a tile are zeroed between the QK GEMM that has already read them and the PV GEMM that must not see a NaN multiplied by an exact zero. | `nonfinite_unused_pages` |
| `logprob_contract` -- a token's output and lse are identical whether its row is computed in prefill, chunked prefill, decode, MTP verify, recompute-after-preemption or a later turn's prompt. | `logprob_contract`, `decode_vs_multirow`, `chunked_prefill` |
| `seg_boundary_lengths` -- lengths at and around every multiple of SEG, where the tree shape changes, a row block straddles a boundary, and the in-run fold fires. | `boundary_lengths` |
| `phase_dependent_program` -- nothing about the request (prompt length, chunk, batch, phase) may select the program. | `logprob_contract`, `role_split_detected` |
| `null_lane_and_empty_batch` -- rows with no keys, empty requests, B = 0, T = 0. | `degenerate_shapes` |
| `occupancy_split_nondeterminism` -- the cut of a tree into runs, the assignment of runs to workers, the worker count, the granularity, the combine worker shape and PDL are all free and must not move a bit. | `exec_override`, `repeat`, `cuda_graph_sm100` |
| `bf16_probability_cast` -- P is cast to bf16 before the PV GEMM, so the kernel is not the float64 reference; the tolerance is measured, not assumed. | `fwd_vs_reference` |
| `tmem_accumulator_aliasing` (new on sm100) -- the two halves of the 512-wide O accumulator share TMEM columns at different data-path offsets, and the two score buffers share columns with each other. A map error shows up as one half of the output being wrong, or as scores from the previous tile. | `fwd_vs_reference`, `boundary_lengths` |
| `score_buffer_reuse` (new on sm100) -- `QK(t+1)` overwrites the score buffer that softmax(t-1) read, with no barrier of its own. The ordering comes from the compute warps' `wait::ld` and `fence::before_thread_sync` before they arrive on `bar_p(t-1)`, and the MMA warp's wait on `bar_p(t-1)` before it issues `QK(t+1)`: a one-tile lag matching the two buffers. (An earlier version of this row credited UMMA in-order retirement; that is what orders `PV(t)` after `PV(t-1)` on the shared O accumulator, not this. The Fable review caught it.) | `repeat` (50 launches), `exec_override` (worker counts that change the tile counts per item), `boundary_lengths` |
| `combine_tree_reassociation` (new in round 2) -- the combine's (L, M) tree is evaluated level-parallel when all its leaves have the same size and by the serial streaming counter otherwise, and the two must be the same tree. They are NOT the same tree when `n % node != 0`: the counter right-associates the descending tail and level pairing left-associates it (303 of 903 `(node, n)` pairs with `node <= 64`, `n <= 129` disagree). A mistake here is a silent bit change in the root of every split row. | `combine_tree_widths` (480 checks: n = 1..20 against the leaf's own fold of the same tree, against `single`, `pairs`, `mixed`, four combine worker shapes, one-group, two worker counts, and batched), `exec_override`, `boundary_lengths` |
| `drain_row_ownership` (new on sm100) -- the in-run fold reads, merges and writes only the rows the block owns (5-20 of 64 at decode), and prefetches the first pending stack node before the TMEM fence. A row-ownership error shows up as a stale or zero partial folded into a neighbour's tree. | `boundary_lengths` (152 checks), `row_placement`, `exec_override` (the plan cuts that change the fold count) |

## Running

```sh
# CPU lane
CUDA_VISIBLE_DEVICES= .venv-sm100/bin/python -m pytest isoexec/ops/attention/mla_sm100/tests -k cpu -q

# GPU, under the lease
python tools/gpu_lease.py -- .venv-sm100/bin/python -m pytest \
    isoexec/ops/attention/mla_sm100/tests/test_conformance_gpu.py -q
python tools/gpu_lease.py -- .venv-sm100/bin/python \
    isoexec/ops/attention/mla_sm100/tests/conformance.py --report /tmp/mla_sm100.json

# measurement (candidate and baseline in ONE lease, alternating order)
python tools/gpu_lease.py -- .venv-sm100/bin/python -m isoexec.ops.attention.mla_sm100.bench \
    --report /tmp/mla_sm100_bench.json
```

`ISOEXEC_MLA_SM100_SEG` and `ISOEXEC_MLA_SM100_HEADS` select the segment span and the head sweep.

## Tolerances

`fwd_vs_reference` compares against `mla_sm90/reference.py`'s float64 oracle over four input regimes
(unit and peaky score distributions, ragged and uniform-decode batches).  The gate is
mla_sm90's measured one -- output error normalised by max|V| below `5.0e-3`, absolute LSE error below
`1.0e-4` -- and the worst this kernel measured on a B200 is

| metric | worst measured | gate |
|---|---|---|
| `out_max_abs_over_vmax` | 2.787e-3 (peaky/ragged) | 5.0e-3 |
| `out_rel_fro` | 1.886e-3 | -- |
| `lse_max_abs` | 2.086e-5 (peaky/ragged) | 1.0e-4 |

The error is bf16 rounding of P and of the output, not a defect: P is cast to bf16 before the PV
GEMM by the recipe.

## Combine worker shape

The combine's worker shape is execution only -- the battery proves every shape gives identical bits
(`exec_override` drives `combine_config` 1 and 3) -- but on Blackwell it is worth up to 22% of a
low-batch long-context decode, because the combine is 38-60% of such a call while moving under a
megabyte.  Measured, B200, ours only, 10 samples, SEG = 512/1024.  **These numbers are from profile
digest `db1bc496d0977065`** (before the drain rewrite and before `-DNDEBUG`); the combine kernel
itself did not change in either, and the leaf change moves the total by -9% to +4% depending on the
row, so the *ordering* of the configs -- which is what picks the threshold -- carries over.  The
`default` column is what `fwd._combine_config` chooses.

| B | kv | h_q | combine rows | default | config 0 (1,32,1) | config 1 (1,16,8) | config 2 (2,2,32) | config 3 (8,1,32) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32768 | 5 | 5 | 55.95 | 56.30 | **55.55** | 70.61 | 105.15 |
| 1 | 131072 | 5 | 5 | 99.87 | 108.24 | **100.30** | 150.08 | 149.04 |
| 1 | 32768 | 20 | 20 | 71.49 | 61.81 | **55.68** | 71.07 | 121.22 |
| 8 | 32768 | 5 | 40 | 172.43 | -- | **159.50** | 169.52 | -- |
| 8 | 32768 | 10 | 80 | 173.25 | -- | **165.82** | 172.90 | -- |
| 32 | 32768 | 5 | 160 | 534.54 | -- | 537.28 | **532.61** | -- |
| 32 | 32768 | 10 | 320 | 541.30 | 618.21 | 562.27 | **542.99** | n/a |

Config 1 launches four CTAs per combine row and sixteen tree groups; config 2 launches half a CTA per
row.  At twenty rows config 2 has ten CTAs and is grid-starved; at 320 rows config 2 has 160, which
fills the machine, and its wider per-thread work wins.  The crossover sits between 80 and 160 rows, so
`fwd._combine_config`'s row threshold is **128** rather than sm90's 16.  That is what turns the
`B = 1, h_q = 20` rows from a loss into a win (`kv = 32768`: 1.058 -> 0.853; `kv = 131072`: 0.923 ->
0.601) and takes 4-8% off the `B = 8` rows.

## Measured results

**Determinism, round 5.**  Profile digest `732a8fc95a3b5512` (re-gated after the dead Q-TMA path was removed from the timed build `67e2c729f2c6872f`; both fingerprints unchanged), two recipes, each gated by the whole
battery: `conformance.py --recipe 1` and `--recipe 2`, seventeen relations, **905 checks at each of
h_q = 5, 10, 20 -- 2715 per recipe, 0 differences**; v1's 39-case fingerprint identical to round 1's
in 39/39, v2's identical in 0/39.  New relation `lazy_rescale_branches`: controlled per-tile maxima
make v2 commit every tile (bitwise equal to v1), keep under a falling max (equal), and keep on a 4-log2
climb (must differ: the witness that the lazy branch ran).  `cuda_graph_sm100` now captures the
backend's recipe (it captured v1 under a v2 backend and failed 8 of 10 until fixed).  v2 against
float64, same gate as v1: worst out error / max|V| 4.6e-3 (v1 2.8e-3; gate 5.0e-3), lse 2.2e-5.
`fa4_agreement.py` (new) compares v1, v2, FA4 and float64 on the same inputs; see DESIGN.md
"Measured results / Round 5".  Timed runs go through `_thermal.py`.

**Determinism, round 4.**  Profile digest `27e1a4d8f52505e0`, CUTLASS 4.3.4, SEG = 512: sixteen
relations, **897 raw-bit checks at each of h_q = 5, 10 and 20, 2691 checks, 0 differences**, and the
39-case fingerprint identical to round 1's build in all 39 cases, on GPU-ef5a8300.  The new relation,
`saturated_decode_cut`, drives 512 identical decode requests (the only way to reach round 4's plan
rule, which needs at least two row blocks per worker) and records the rule's run target as a witness,
so its pass cannot be vacuous.  The three interim round-4 builds (`4859d07e23e88fd8`,
`d4265081986b9872`, `682728a4032426c6`) were gated to the fifteen-relation counts (885 x 3, 0
differences, 39/39) on GPU-087b0f09, GPU-feda1f0f and GPU-51c31609.  Round 4's first half leaves every floating-point opcode count exactly
where round 3 had it; its store-loop split moves `FMUL`/`MUFU`/`FSETP` by 14 each statically
(a hoisted `div.full.f32` denominator prefix), so as in round 3 the fingerprint and the battery are
the evidence.  Timed runs now go through [_thermal.py](_thermal.py) -- see DESIGN.md "Remaining
gaps" 15.

**Determinism, round 3.**  Profile digest `6fe7c0829b020aae`, CUTLASS 4.3.4, SEG = 512, B200
(GPU-ef5a8300 / GPU-e8754e6d / GPU-51c31609 / GPU-feda1f0f).  Fifteen relations, **885 raw-bit
checks at each of h_q = 5, 10 and 20: 2655 checks, 0 differences**, and the 39-case fingerprint
below is identical to round 1's build in all 39 cases.  Round 2's shipped build
(`14c1e4ad5a515a07`) and round 3's interim `e4815cebf2b84b55` gave exactly the same counts.  Round
3's last change **rolls a loop**, so unlike every earlier one it changes static SASS opcode counts
(`FMUL` 2218 -> 762 and so on) while leaving the dynamic ones alone -- which is why the fingerprint
and the battery, not the opcode census, are the evidence for that build.  Round 1 was 405 per head count; the 480 new ones
are `combine_tree_widths`, which round 2 added because it gates the level-parallel combine.

**A second kind of evidence, new in round 2: a raw-bit comparison against round 1's build.**  The
relations prove the implementation is internally deterministic; they do not prove that a NEW build's
bits equal the SHIPPED build's, which is the actual claim when a change is called execution-only.  So
every round-2 build was also run through a fixed 39-case fingerprint -- decode uniform and ragged,
prefill, tree widths n = 1..17 at one and three query rows, all at h_q in {5, 10, 20} and SEG in
{512, 1024}, plus nine execution overrides -- and compared by sha256 of the raw output and lse bytes
against the same fingerprint taken on round 1's build.  **39 of 39 identical on every round-2
AND round-3 build.**  The A/B harness used for the timings does the same check a second way and in the same
process: it compiles round 1's leaf and combine and the candidate's into ONE extension under two
namespaces and calls `torch.equal` on both outputs after measuring them.

The battery was run on **nine successive builds of this kernel** across the three rounds and gave 0
differences on all nine, which is itself the evidence that the revisions are execution and not
recipe:

| digest | round | leaf / combine | registers | battery |
|---|---|---|---:|---|
| `db1bc496d0977065` | 1 | drain writes all 64 rows, no `-DNDEBUG` | 218 | 13 relations, 1185 checks, 0 differences |
| `7dfbc1acbb46f96b` | 1 | drain owned rows only + node prefetch, `-DNDEBUG` | 255 | 14 relations, 1215 checks, 0 differences |
| `ff4303f4d7757eb2` | 1 (shipped) | drain owned rows only, `-DNDEBUG` | 213 | 14 relations, 1215 checks, 0 differences |
| `d8cc72eaced6c720` | 2 | UMMA descriptor chains + level-parallel combine stage B | 255 (264 B spilled) | 15 relations, 885 checks at h_q = 5, 0 differences |
| `e7154070f81209e4` | 2 | + one `wait::st` for the O correction, + makespan run sizing | 255 (264 B spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences |
| `14c1e4ad5a515a07` | 2 (shipped) | + per-chunk KV arrival (18 mbarriers) | 255 (4 B spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences |
| `ddadf5870617e7fc` | 3 | `bar_pv` wait moved below the softmax, P held in 16 registers | 255 (4 B spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences |
| `e4815cebf2b84b55` | 3 | + the three deferred source-comment corrections | 255 (4 B spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences; 39/39 raw-bit identical to round 1 |
| `6fe7c0829b020aae` | 3 (shipped) | + the drain's chunk loop rolled (196 KB -> 114 KB of code) | 255 (0 spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences; 39/39 raw-bit identical to round 1 |
| `4859d07e23e88fd8` | 4 | + `PARTIAL_WIDTH` 516 -> 520, the fold stack relaid out in the drain's walk order, and the two deferred header comments | 253 (0 spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences; 39/39 raw-bit identical to round 1 |
| `d4265081986b9872` | 4 | + the publish store loop split by `lr` | 253 (0 spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences; 39/39 raw-bit identical to round 1 |
| `682728a4032426c6` | 4 | + the fold's node loads guarded by the lane's row predicate, and the fourth review's comment corrections | 253 (0 spilled) | 15 relations, 885 checks at each of h_q = 5, 10, 20, 0 differences; 39/39 raw-bit identical to round 1 |
| `27e1a4d8f52505e0` | 4 | + the saturated uniform-decode cut rule (plan kernel only; leaf and combine SASS byte-identical to the row above) | 253 (0 spilled) | 16 relations (new: `saturated_decode_cut`), 897 checks at each of h_q = 5, 10, 20, 2691 in all, 0 differences; 39/39 raw-bit identical to round 1 |
| `67e2c729f2c6872f` | 5 (timed) | **Q in TMEM + a third KV stage, grouped Q readiness, conditional row spreading, fold scales in registers; recipe v2 as a second instantiation** | **232 (0 spilled)** | **v1: 17 relations (new: `lazy_rescale_branches`), 905 checks at each of h_q = 5, 10, 20, 2715, 0 differences; 39/39 raw-bit identical to round 1.  v2 (`--recipe 2`): the same 17 relations, 2715 checks, 0 differences; its own fingerprint (0/39 equal to v1, as a new recipe must be)** |
| **`732a8fc95a3b5512`** | **5 (shipped)** | **dead Q-TMA path removed (`load_q_window`, `bar_q`, `SmemLayoutQ`, Q descriptor); no functional change** | **232 / 234 (v2), 0 spilled** | **v1 and v2: 17 relations, 2715 checks, 0 differences each; v1 39/39 identical to round 1, v2 39/39 identical to `67e2c729`** |

`boundary_lengths` (152 checks) is what gates the in-run fold; `combine_tree_widths` (480) is what
gates the combine's tree; `row_placement` and `exec_override` cover the row-ownership half.

| relation | checks per head count | what held |
|---|---:|---|
| `fwd_vs_reference` | 2 | float64 oracle, four input regimes, within the measured tolerances above |
| `logprob_contract` | 40 | one program per row across prefill / chunked prefill / decode / verify / later-turn prompt |
| `batch_composition` | 30 | a row's bits do not depend on which companions share the batch |
| `decode_vs_multirow` | 16 | decode == the same token inside a multi-row unit |
| `chunked_prefill` | 12 | any chunk cut gives the prefill bits |
| `exec_override` | 48 | granularity single/whole/pairs/mixed, worker counts 1..1000, reversed lists, item/fold cost overrides, combine worker shapes, PDL off, and four plan-capacity modes |
| `page_permutation` | 24 | physical page layout and block-table padding are invisible |
| `row_placement` | 16 | a row's bits do not depend on its lane, m_block slot or worker |
| `repeat` | 4 | 50 launches, bit-identical |
| `boundary_lengths` | 152 | lengths at and around every multiple of SEG, straddling row blocks, the in-run fold |
| `nonfinite_unused_pages` | 40 | NaN/Inf/garbage past `seqused_k`, in unreferenced pages and behind table padding never reach the arithmetic |
| `degenerate_shapes` | 7 | rows with no keys, empty requests, B = 0, T = 0 |
| `role_split_detected` | 4 | the negative control: a program that switched on row role would be caught |
| `cuda_graph_sm100` | 10 | a captured full-decode graph replayed with new lengths, pages and a null lane == eager (measured at h_q = 5) |
| `combine_tree_widths` | 480 | tree widths n = 1..20 stated explicitly (`boundary_lengths` only reaches n <= 5 at SEG = 512): each width against the leaf's OWN in-run fold of the same tree (`granularity = whole`, where the combine does not run), against `single` (all leaves equal, the level-parallel path), against `pairs` (node = 2, so an odd n takes the serial fallback), against `mixed`, against combine worker shapes 0-3 including the `__ldg` one, against the one-group debug tree, at worker counts 1 and 1000, and inside one batch |

`cuda_graph` (the sm90 file's own) reports **n/a** for this backend by design: it hard-imports the
sm90 kernel, which cannot build on a Blackwell box.  `cuda_graph_sm100` states the same claim.
