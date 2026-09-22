# Gated DeltaNet core on SM90 (`gdn_sm90`), arithmetic version 1

A hand-written CUDA family for the gated delta rule (Qwen3.5/3.6 linear attention): **one arithmetic
identity for decode, prefill, chunked prefill and trainer forward**, plus a fast non-deterministic
backward. Head geometry `head_k_dim = head_v_dim = 128`, bf16 activations, fp32 state, any head counts
with `hv % hk == 0` (6, 12, 5, 3 … are fine — nothing here wants a power of two).

```python
from isoexec.ops.gdn.gdn_sm90 import decode, prefill                 # forward primitives
from isoexec.ops.gdn.gdn_sm90.integration import gdn_sm90_core       # trainer forward + backward

o = prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens,           # [T, hv, 128] bf16
            state=pool, slot_in=slots,                            # pool [P, hv, 128, 128] fp32, slots int32
            max_seqlen=max_query_len)                             # optional, steers the plan only
o = decode(q, k, v, a, b, A_log, dt_bias, pool, slots)           # one token per sequence
o = gdn_sm90_core(q, k, v, a, b, A_log, dt_bias, cu_seqlens)     # autograd (trainer)
```

`q, k` are the **raw** post-conv projections `[T, hk, 128]` (l2 normalization is in-kernel), `v` is
`[T, hv, 128]`, `a, b` are the gate and beta logits `[T, hv]`, and `A_log, dt_bias` are `[hv]` fp32 or
bf16 (both are read natively; no per-call cast kernel). A negative slot is a NULL lane: it reads and
writes nothing. `T = 0`, empty sequences inside a pack, and strided (non-contiguous) q/k/v views are
accepted.

## Numerical contract (identity `cuda_recurrence_v1`)

The recipe is the strict per-token recurrence. It lives in one header, `csrc/recipe.cuh`, and every
kernel of the family calls those inline functions and nothing else. Per token `t`, head `h`
(`(+) (-) (*) (/)` are RN single operations, `fma` is one RN fused multiply-add, `bf` is the exact
bf16→fp32 widening, `bf16_rn` the RN narrowing):

```
ss_k = FOLD32( chunk c: fma-chain over i<4 of kf[4c+i]^2, seeded +0 )   ik  = rsqrt_rn(ss_k (+) 1e-6)
ss_q = FOLD32( ... qf ... )                                            iqs = rsqrt_rn(ss_q (+) 1e-6) (*) 2^-3.5
kn_j = kf_j (*) ik                                                     qn_j = qf_j (*) iqs
x    = bf(a) (+) dt_bias      sp = x <= 20 ? log1pf(expf(x)) : x       g = expf( -(expf(A_log) (*) sp) )
beta = 1 (/) (1 (+) expf(-bf(b)))
per value row r, from the fp32 state row S_r (128 elements):
  sd_j  = S_rj (*) g
  acc   = FOLD32( chunk c: fma-chain over i<4 of (sd, kn), seeded +0 )
  u     = (bf(v_r) (-) acc) (*) beta
  S'_rj = fma(u, kn_j, sd_j)
  o     = FOLD32( chunk c: fma-chain over i<4 of (S', qn), seeded +0 )      out_r = bf16_rn(o)
```

* **FOLD32** is the declared fold: the 128 elements are cut into 32 fixed chunks of 4 (chunk `c` owns
  elements `4c..4c+3`), each chunk is an ascending fma chain seeded with `+0`, and the 32 chunk partials
  are merged by the adjacent-pairs balanced tree — realized as a lane butterfly with ascending offsets
  1, 2, 4, 8, 16, which is that tree (IEEE addition is commutative, so every lane ends with the same
  bits). The chunk map is part of the identity; which thread owns a chunk is not.
* **State** is fp32 `[V, K]`, transported and stored without conversion. The only narrowing in the whole
  program is the single `bf16_rn` of the output.
* **Providers**: `expf`, `log1pf`, `__frsqrt_rn`, `__fdiv_rn`, `__fmaf_rn`, `__fadd_rn`, `__fmul_rn`,
  `__fsub_rn`. The compiler profile is part of the identity: `sm_90a`, `--fmad=false` (no contraction
  the source did not ask for), `--ftz=false` (subnormal state rows survive; a gate exercises them).
* Nothing in the recipe reads batch size, batch composition, packing, position in the pack, chunk split
  point, window size, rows per thread, threads per block, grid shape or kernel. Those are the execution
  plan, and `tests/test_sm90_gpu.py` proves bit equality across all of them.
* Version 1 does **not** claim bit equality with FLA, vLLM, FlashInfer or the retained `gdn_sm90/gdn_cpr.py` CPR
  chain. It is a class of one; its sites agree with each other by construction.

### Execution plans (free)

| Knob | Values | Chosen by |
|---|---|---|
| rows per lane (prefill) | 1, 2, 4, 8 | `choose_plan`: few workers → 1 (latency), many → 2 (throughput) |
| lanes per row (prefill) | 32, 16, 8, 4 — where FOLD32 is cut between in-thread tree and butterfly | `choose_plan`: fewer lanes = less cross-lane work per row, longer chain |
| window (prefill) | 8, 16, 32 tokens per staged copy | `choose_plan` (measured table, `PERFORMANCE.md`) |
| rows per lane (decode) | 1, 2, 4, 8, 16, 32 (1 and 2 split a head's rows over 4 / 2 workers) | `choose_decode_rows(batch)`: tiny batches want more workers per head |
| worker shape | (sequence, value head, row group) | derived from the above |

A prefill worker keeps its rows' state in registers for the whole sequence, streams token records
through a two-stage shared-memory pipeline of bulk copies, and writes outputs with one bulk copy per
window. Decode computes the token preparation in-worker, so a decode step is a single launch with no
workspace and no host interaction — capturable in a CUDA graph, NULL lanes included.

## Why the strict recurrence (and what was rejected)

The tension is the one in `docs/dtir.md` §7: prefill wants to parallelize over T, decode cannot.

* **Chosen — strict token recurrence, row-parallel.** Rows of the state are independent chains, so the
  128 value rows of a head split across workers freely, and every site runs the *same* per-token
  arithmetic. Decode == prefill == trainer is then true by construction, with no resynchronization, no
  chunk buffers and no extra state. The cost is that prefill is serial in T: measured floor ≈ 47 ns per
  token per worker of pure arithmetic (micro-benchmark, 32 lanes, fused two-token schedule) plus
  ≈ 30 ns per lane-varying shared-memory load, i.e. ~110-160 ns per token; 2048 tokens ≈ 0.32 ms, which
  is where the 2.7-4.6× graph-mode gap to FlashInfer's chunked form comes from (`PERFORMANCE.md`).
* **Rejected — chunk (WY/UT) form with decode resynchronization** (the retained `gdn_sm90/gdn_cpr.py` CPR path).
  It parallelizes prefill over chunks, but a token's bits then depend on the chunk boundary, so decode
  must reproduce the chunk arithmetic at every boundary. Measured cost of that boundary pass in the
  current implementation: **0.88-1.7 ms per 64 decode steps** (`gdn.cpr:boundary_resync`,
  `/mnt/local_storage/logs/gdn-bench-20260917/report.md`), it is host-driven (not capturable), and it
  needs a 64-token k/v/g/beta buffer per sequence per layer (~200 KB at engine TP8) on top of the state.
  It also does not remove the recurrence work in prefill: CPR still runs a segmented token scan for the
  outputs, which is why its prefill is 0.23-1.00 ms (graph) where this family is 0.32-0.64 ms with no
  resync at all.
* **Rejected — chunk form with chunk-shaped decode** (decode reproduces the intra-chunk WY arithmetic
  incrementally). It keeps prefill fast, but decode then carries the chunk's key buffer and a growing
  triangular solve, and every site needs MMA row-invariance as a proof obligation. The forward would be
  faster on packed prefill and slower, larger and much harder to prove at decode; with the engine's
  decode-dominated RL workload that is the wrong trade.
* **Rejected — position-anchored prefix tree** (associative scan over the affine maps `A_t = g_t(I -
  β k kᵀ)`). Exact parallelism over T, but each decode step would compose 128×128 matrices (≈ 2 M
  mul-adds per token per head instead of 50 k) and carry O(log T) matrix nodes per sequence.
* **Rejected — tensor-core (WGMMA) per-token GEMMs.** The per-token contractions are `128×1×128`; a
  warpgroup MMA needs `N ≥ 8` and its commit/wait round trip dominates a 50 ns token step, and the
  operands would have to be tf32/bf16 (the state is fp32). Measured: the scalar 32-lane step is
  ~47 ns/token; a WGMMA-shaped step could not be made competitive at N=1.

Two execution facts drove the final shape of the kernels, both measured here (micro-benchmarks in
`/mnt/local_storage/isoexec-gdn-sm90/scratch/`): a *lane-varying* shared-memory load costs ~30 ns while a
broadcast (same address in every lane) load is nearly free, and a lane-predicated store costs the same
~30 ns while an unpredicated broadcast store of the identical value is nearly free. The token record
layout (chunk-contiguous kn/qn, per-token gate word, per-row-group v) and the output staging follow from
that.

## Backward (no determinism requirement)

`integration.gdn_sm90_core` runs this family's deterministic forward and, when gradients are needed,
gets them from upstream FLA's **chunked** Triton kernels (`chunk_gated_delta_rule`, in-kernel l2norm,
gating and beta-sigmoid), which recompute their own forward. Differentiating the token recurrence
directly would be ~3× the forward's serial cost and needs cross-row reductions of `dq`/`dk`; the chunked
backward is tensor-core work and wins by a wide margin. Gradients for `q, k, v, a, b, A_log, dt_bias`
agree with a float64 autograd reference to ≤ 2e-2 relative (bf16 gradient dtype) and with FLA's own
gradients to ≤ 5e-2 relative. The backward is not bitwise reproducible, by design; the forward it
differentiates is.

## Performance (H100, production shapes)

`/mnt/local_storage/logs/gdn-sm90-bench-20260917/` — produced by
`bench_gdn_isoexec_vs_vllm.py --sm90 --sites gdn.core`, the same methodology as the 2026-09-17 baseline
(CUDA events, 5 warmup + 20 timed calls, eager and CUDA graph, identical inputs for all three arms).
Ratios are `gdn_sm90 / native` and `gdn_sm90 / current IsoExec (CPR)`; below 1 means this family is
faster. See `PERFORMANCE.md` for the full three-model table.

## Wiring

`ops/_dispatch.FAMILIES["gdn"]` names this package on the arch it is proved on, and both sides read that
one row. The **trainer** core binding (`runtimes/eager/host.gdn_core_native_cpr`, the target of mcore's
`chunk_gated_delta_rule` shim) asks the seam and calls `integration.gdn_sm90_core`; the forward is bitwise
the standalone `prefill`. The **engine** side is `runtimes/vllm/wrapper.GDNStateLayer._build_pool` ->
`ops/gdn/gdn_sm90/gdn_sm90_state.Sm90GDN`, which replaces `ops/gdn/gdn_sm90/gdn_cpr_state.CprGDN`'s conv state, open-chunk
buffers and resync driver with the running state alone. The op table does not move, so the cross-host
guard is check 3's comparison of `ops/_dispatch.resolved()`.

## Build and layout

```
csrc/recipe.cuh     the arithmetic identity (every kernel calls only these)
csrc/pipeline.cuh   mbarrier + bulk-copy staging helpers (execution only)
csrc/prep.cu        token preparation and the two pure data movements
csrc/recur.cu       windowed recurrence (prefill / chunked prefill / trainer forward)
csrc/decode.cu      single-token recurrence over the pooled state
ops.py              forward API and execution plans;  integration.py  autograd for the trainer
reference.py        float64 oracle;  tests/  the gate battery (claim map in tests/README.md)
```

The extension builds on first use into `$ISOEXEC_GDN_SM90_BUILD_DIR` (default
under `TORCH_EXTENSIONS_DIR/isoexec/gdn-sm90`, with a user-cache fallback), never inside the repository.
`ISOEXEC_GDN_SM90_BUILD_VERBOSE=1` prints the ptxas resource report (the kernels use 32-121 registers,
no spills). sm_90a only; other architectures are rejected by the loader's gencode.

## Shared implementation ownership

The SM90 trainer runs `integration.gdn_sm90_core`: CUDA recurrence forward and the
owned FLA loader's chunked backward. Loader errors propagate; there is no second
import path that can bypass its source selection and initialization.

The vLLM wrapper constructs `Sm90GDN`, which inherits allocation, slot ownership,
reset and buffer publication from `RecurrentGDN`. `gdn_cpr_state` supplies shared
layer registration and lifecycle helpers; `gdn_cpr_sleep` owns arena discard and
reset across the weight-transfer window. These remain active SM90 machinery.

SGLang and vLLM both construct the state pool through the architecture-neutral
GDN factory, which selects `Sm90GDN` on SM90. The older CPR implementation and
vendored FLA forward kernels remain in reference paths and comparison tests;
their presence does not mean the current engine uses CPR. Some state lifecycle
helpers are shared with the SM90 implementation. Conv's vendored module remains
the installed fn/update binding surface and a provenance/parity reference.
See [the CPR follow-up](vendored_fla/TODO.md) for the dependency audit and the
requirements for reconsidering chunked forward execution.

The unused native-vLLM `QwenGatedDeltaNetAttention` monkey-patch installer and its
private model-state bridge have been removed. The unified wrapper's GDN core,
metadata handling and scheduler lifecycle driver remain unchanged.
