# mla_sm90: deterministic absorbed MLA on SM90, derived from FlashMLA

Status: design contract for the implementation workstreams (forward, backward, integration/tests).
The DTIR guideline this follows is `IsoExec/docs/dtir.md` (read sections 0, 2, 3, 8, 9).

## Why

Today IsoExec's MLA runs FA3 `flash_attn_with_kvcache(qv=...)` pinned to `num_splits=1`
(`ops/attention/mla_absorbed.py`, `ops/attention/mla_fa3.py`). That pin is the "unsplit chain" program: at decode, batch
size 16 and 2560 context it is 2.5x FlashMLA, and at batch 1 with a 131k context it is 36x (CUDA-graph
timings from `/mnt/local_storage/logs/mla_bench/graph/report.md`, produced by
`/home/ray/default/bench_mla_fa3_vs_flashmla.py`). The goal is performance close to or better than
FlashMLA, with DTIR determinism.

## What FlashMLA's SM90 dense decode does (source: /home/ray/default/FlashMLA, HEAD ba89a34)

- `csrc/kernels/sm90/decode/dense/splitkv_mla.cuh`: the worker body. Grid is
  (m_block of 64 query rows, kv head, SM part). A worker walks a contiguous range of (request, KV
  blocks), one 64-token KV tile at a time, with two warpgroups (block pairs, V left/right halves),
  running-max rescaling (`sM`, `scale_for_old = exp2f(old_max - new_max)`), bf16 `P` (`rPb`), float32
  `rO`/`rL`, a 4-lane XOR butterfly for `rL`, and a 2-way warpgroup add. With no split it writes
  `(bf16)(rO/rL)` directly; otherwise it publishes a normalized partial `rO/rL` and `lse`.
- `csrc/kernels/smxx/decode/get_decoding_sched_meta/`: **nondeterministic segmentation.**
  `payload = ceil(total_blocks / num_sm_parts)`, where `num_sm_parts = num_sms / h_k / ceil(s_q*h_q/h_k/64)`.
  Segment boundaries therefore depend on the whole batch's KV occupancy and on the SM count. This is
  exactly the DTIR failure "split-KV kernels pick the split count from occupancy".
- `csrc/kernels/smxx/decode/combine/combine.cu`: merges **normalized** partials:
  `global_lse = log2(sum 2^(lse_i - max))`, then `out = sum 2^(lse_i - global) * o_i` in split order.
  That is a different program from one normalization at the end, and its inputs come from the
  nondeterministic segmentation.
- There is no SM90 dense prefill kernel and no SM90 backward. `dense_fwd.cpp` and `dense_bwd.cpp` are SM100 MHA
  cutlass. The SM90 dense decode kernel accepts `s_q > 1` with a causal mask.
- FlashMLA's prefill is slow at batch > 1 because the grid has no batch axis: an SM part walks requests
  serially. This is where a DTIR scheduler can beat it.

## Target geometry (deployment-fixed)

GLM-4.7-Flash absorbed MLA: q = [q_latent 512 | q_pe 64] = 576, KV = [c_kv 512 | k_pe 64] = 576,
V = c_kv (512), h_k = 1, h_q per rank in {5, 10, 20}, bf16, page = KV tile = 64 tokens,
scale = 1/sqrt(256). Max context: a table axis (e.g. 8k, 32k, 131k, 202k).

## The numerical programs (identity; any change here is a new version)

Logical coordinates: query row r of request b sits at logical position
`p = seqused_k[b] - q_len_b + i` (right-aligned, causal). It attends keys `[0, p]`, so its border is
`p + 1`. Batch slot, packing, page ids, chunk offsets and grid are invisible to the arithmetic.

### Leaf program: one segment of KV `[a, e)` for one row

Keep the FlashMLA SM90 worker arithmetic verbatim, unless a change is needed to make it
position-anchored:
- KV tile = 64 tokens anchored at key 0. Blocks are consumed in ascending logical order. The warpgroup
  pairing (even/odd block, V left/right halves) is anchored at the segment's first block, and
  `a` is a multiple of 128, so the parity is logical.
- Per tile: QK GEMM (576 wide, K-major, fixed tile order), masked scores replaced by
  `MAX_INIT_VAL` **before** the max. Row max via the fixed 4-lane butterfly. `new_max`,
  `scale_for_old = exp2f(old - new)`, `P = exp2f(s*scale_log2 - new_max)`, bf16 cast of P, PV GEMM
  into rescaled `rO`, `rL = rL*scale + cur_sum`. Same lane/warpgroup reductions as FlashMLA.
- Reset at every segment start: `sM = MAX_INIT_VAL_SM`, `rO = 0`, `rL = 0`. A worker that continues an
  accumulator across a segment boundary has produced the flat chain; it is a bug and must be refused.
- Value padding beyond the border within a tile is finite (OOB V filled with 0, as FlashMLA does).
  Garbage or NaN pages beyond `seqused_k` must not reach any arithmetic.
- Leaf state (the partial) is full precision: `O[512] float32`, `L float32`, `M float32` (log2
  frame, i.e. FlashMLA's raw `rO`, `rL`, `sM`) per (row, q head). It is never normalized before the merge.
- A row's arithmetic must not depend on which m_block slot, thread lane or worker holds it. The test
  suite checks this.

### One program for every row (prefill == decode, role-free)

A token's output (and therefore its logprob) must be bitwise identical whether its row is computed in
prefill, chunked prefill, decode, MTP verify, recompute-after-preemption, a later turn's prompt, or the
trainer. Row role (prompt vs generated) is NOT a stable property of a token: multi-turn/agentic RL
feeds generated tokens back as prompt, and engines re-prefill generated tokens. So there are no roles:

- Every row at logical position `p` uses segments of `SEG` tokens anchored at key 0:
  `[kSEG, min((k+1)SEG, p+1))` for `k < n = ceil((p+1)/SEG)`, merged by the **canonical balanced tree**
  (level 0 adjacent pairs `(0,1),(2,3),...`, then pairs of pairs, i.e. the ascending-offset butterfly over
  segment index). A node without a partner (index >= n) is carried up verbatim, never added to an empty
  state. `n = 1` rows take `root(leaf)`.
- The program is a function only of (row's logical position, KV bits, deployment constants). Nothing
  about the request (prompt length, chunk, batch, phase) may select it.
- `SEG` is deployment-fixed: table over (h_q per rank, max context), multiple of 128, regret-chosen over
  prefill AND decode costs together (prefill now pays partial publication + merge beyond SEG). Candidates
  256 / 512 / 1024 (larger SEG is cheaper for prefill, slower for small-batch long-context decode).
- Prefill-shaped work (multi-row units) may evaluate the tree however it likes for speed — publish
  partials to the combine kernel, or an in-kernel merge stack in shared memory — as long as it is the
  identical tree with identical operand orientation. A flat chain across segments is a different program
  and must be refused.

### Merge operator (state = (O[512], L, M), float32, `--fmad=false`)

```
merge(a, b):            # a = lower segment index, always the left operand
  M  = max(a.M, b.M)
  sa = exp2f(a.M - M);  sb = exp2f(b.M - M)
  O_j = a.O_j*sa + b.O_j*sb      (per element, left term first, no contraction)
  L   = a.L*sa + b.L*sb
root(s):
  L' = (s.L == 0 || s.L != s.L) ? 1 : s.L          # FlashMLA's policy, applied only at the root
  out = (bf16)(s.O / L')                          # the one rounding
  lse = logf(L') + s.M / M_LOG2E                  # the lse formula of FlashMLA's no-split path
```

An `n = 1` row takes `root(leaf)`. This matches FlashMLA's no-split bits.

### Scalar/tensor-core profile

All kernels of this op (forward leaf, plan, combine; backward) are compiled with **one** declared
profile: FlashMLA's performance flags with FMA contraction disabled —
`-gencode=arch=compute_90a,code=sm_90a --fmad=false --ftz=true --prec-div=false` (FTZ and fast
division allowed; no `--use_fast_math`, since it re-enables contraction). Decided 2026-09-17 by the user:
the requirement is determinism, not a particular rounding identity. FMA stays off because contraction can
differ between template instantiations (decode vs multi-row vs combine), which would break cross-kernel
bit equality. The profile is part of the identity (`profile_digest`); every kernel of the op must share it.

## Execution (free, must not affect bits)

- A **work item** is a **run**: (request, m_block of 64 query rows, segments [k0, k1)) whose range is a node
  of the canonical tree of every row it publishes -- k1 - k0 a power of two with k0 a multiple of it, or the
  whole range [0, n). A run of one segment is the smallest item. Rows of an m_block whose border is at most a
  segment's start are **empty for that segment**: an integer test, with nothing published and no merge. Only a
  row block whose rows all have the same segment count may run as a multi-segment item, since a run publishes
  one node for all of its rows; a row block that straddles a segment boundary runs as single segments.
- A worker walks a list of items, resetting the accumulator at every segment. Inside a run it folds the
  segments **in place** with exactly the tree's merges (`M = max(Ma, Mb); sa = exp2f(Ma - M); sb = exp2f(Mb - M);
  O = Oa*sa + Ob*sb; L = La*sa + Lb*sb`), keeping the pending nodes on a per-worker stack in global memory:
  which operand sits in registers and which in memory cannot change the bits (products round separately,
  IEEE addition commutes). The cut of a tree into runs, the assignment of items to workers, their order, the
  PDL chaining and the TMA pipelining are all free; tests force alternatives through a debug override.
- Combine: a separate narrow kernel over (row, q head) evaluates the rest of the canonical tree from the
  **nodes** published in global memory -- a stream of (first leaf, size) pushed and merged while the two top
  nodes have equal size, which performs exactly the tree's remaining merges (two-pass grouped evaluation is
  allowed if it evaluates the identical tree). A row block that runs as one whole run needs no combine entry.
- Plans (item lists, partial slots, combine rows) are built per step and reused across layers. Everything
  must be CUDA-graph capturable with fixed-capacity buffers (vLLM/SGLang full decode graphs); the plan splits
  trees only while partial slots and combine rows are available, so the partial buffer stays bounded.

## API contract (python, `isoexec.ops.attention.mla_sm90`)

Owned by the forward stream (`fwd.py`, `csrc/fwd/`):
```python
mla_sm90_fwd(q, kv_cache, block_table, cu_seqlens_q, seqused_k, softmax_scale,
             seg_tokens, max_seqlen_q, plan=None, out=None, exec_override=None)
  -> (out: bf16 [T, h_q, 512], lse: float32 [T, h_q])
# q: bf16 [T, h_q, 576] packed varlen; kv_cache: bf16 [num_blocks, 64, 1, 576];
# block_table: int32 [B, max_blocks]; cu_seqlens_q: int32 [B+1]; seqused_k: int32 [B] (includes the queries);
# plan: optional, from mla_sm90_plan(...)
mla_sm90_plan(cu_seqlens_q, seqused_k, seg_tokens, h_q, max_seqlen_q, capacity=None) -> plan
```
Backward (`bwd.py`; no custom kernel, see "Backward program"):
```python
mla_sm90_attention_grads(grad_y, q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, y, lse, cu_seqlens, max_seqlen, scale)
  -> (d_q_nope, d_q_pe, d_c_kv, d_k_pe, d_w_uk, d_w_uv)   # FA3 varlen backward on the per-head basis
```
Owned by the integration/test stream (`ops.py`, `spec.py`, `reference.py`, `tests/`):
```python
mla_sm90_attention(q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, *, seq_lens, scale, seg_tokens)
# autograd; pack_latent(page=64), absorb_query/unabsorb_output (batch-invariant bmm), fwd/bwd above
```

## Backward program (trainer only; NOT required to be deterministic)

Decided 2026-09-17 by the user: the backward has no determinism requirement. Pick whatever is fastest
end to end on RL training shapes (packed 20480-token microbatches, sequences <= 10240, h_q 5/10/20), as
long as the gradients are correct (checked against the float64 reference). Atomic accumulation,
FA3-style async bulk reduce-adds, the per-head (unabsorbed) basis, and non-batch-invariant projections
(aten bmm) in the backward are all allowed. The forward (outputs, lse, logprobs) keeps every determinism
requirement above; the backward must not change forward bits.

Chosen: FA3's own varlen backward (`deterministic=False`) on the decompressed
per-head basis `Q = [q_nope | q_pe]`, `K = [W_uk c | k_pe]`, `V = W_uv c`, fed the forward's `y` and `lse`
(no recompute), with cuBLAS projection gradients. Custom SM90 backward kernels (absorbed two-pass, per-head)
were built, measured slower on the RL shapes, and deleted.

### Why no custom kernel (measured 2026-09-17, H100, CUDA events, mean of 20, leaf grads end to end)

| h | pack | iso_op_bwd (today) | native FA3 fwd+bwd, auto splits, det=False | native torch varlen fwd+bwd | SM90 per-head kernels | **chosen** | chosen vs iso |
|---|---|---|---|---|---|---|---|
| 5 | 2x10240 | 8.24 | 4.56 | 8.28 | 5.40 | **3.60** | 2.29x |
| 5 | 4x5120 | 4.80 | 2.80 | 4.79 | 3.44 | **2.34** | 2.05x |
| 5 | 8x2560 | 2.98 | 1.95 | 2.88 | 2.44 | **1.68** | 1.77x |
| 5 | mixed8 | 4.53 | 2.59 | 4.43 | 3.25 | **2.22** | 2.04x |
| 5 | 1x32768 | 36.68 | 20.44 | 36.89 | 24.07 | **15.76** | 2.33x |
| 10 | 2x10240 | 15.45 | 8.80 | 15.44 | 10.55 | **7.08** | 2.18x |
| 10 | 4x5120 | 8.88 | 5.33 | 8.90 | 6.63 | **4.46** | 1.99x |
| 10 | 8x2560 | 5.49 | 3.58 | 5.41 | 4.69 | **3.15** | 1.74x |
| 10 | mixed8 | 8.31 | 4.98 | 8.31 | 6.31 | **4.18** | 1.99x |
| 10 | 1x32768 | 72.60 | 39.59 | 72.64 | 48.88 | **30.73** | 2.36x |
| 20 | 2x10240 | 29.85 | 18.61 | 29.80 | 21.01 | **14.18** | 2.11x |
| 20 | 4x5120 | 17.12 | 10.46 | 17.09 | 13.18 | **8.72** | 1.96x |
| 20 | 8x2560 | 10.39 | 6.94 | 10.40 | 9.29 | **6.04** | 1.72x |
| 20 | mixed8 | 16.02 | 9.91 | 16.02 | 13.17 | **8.23** | 1.95x |
| 20 | 1x32768 | 145.49 | 79.19 | 145.94 | 100.68 | **62.91** | 2.31x |

ms; `mixed8` = [7700, 4100, 3000, 2048, 1500, 1100, 600, 432]. Kernel-only TFLOPs (1280 mul-adds per
(query, key, head) pair) of the chosen path: 100-224; native FA3 fwd+bwd at 1792/pair: 121-243.

- `iso_op_bwd` and torch varlen recompute the forward (torch varlen is FA3 with its default splits).
- Custom SM90 kernels that were built, measured and deleted: an absorbed two-pass kernel (576/512 wide,
  2752 mul-adds per pair; 0.6-0.9x of `iso_op_bwd`) and a per-head two-pass kernel (1792 per pair; above).
  FA3's hdim-256 backward is faster than both on every RL shape.
- Using bf16 cuBLAS bmm for weight gradients matters: float32 weight-gradient bmm cost ~5 ms at h=20.

## Acceptance

- Bitwise relations (tests/, forward only): batch composition and order; decode row == prefill row == chunked-prefill row at
  the same position (every row, no roles; this is the logprob contract); chunked == unchunked prefill; execution overrides (run granularity, worker count, walk order, schedule cost model, combine shape);
  page-table permutation; row placement; 50x repeat; boundary lengths (SEG±1, multiples of 64 and 128);
  NaN in unused pages; T = 0 and profiling shapes.
- Numerical agreement with a float64 reference (tolerance) for forward and backward.
- Performance (CUDA-graph, `bench_mla_fa3_vs_flashmla.py` grid, h_q 5/10/20): decode within 1.05x of
  FlashMLA HEAD in every case; prefill and chunked prefill at most min(FlashMLA, FA3 ns1) x 1.05. Stretch goal:
  beat FlashMLA on batched prefill. Backward faster than today's unabsorbed torch varlen FA3 backward.

## Build environment

- Python: `/mnt/local_storage/isoexec-build-clean/envs/core/bin/python` (torch 2.14 cu130).
- CUDA 13 toolkit: `CUDA_HOME=/mnt/local_storage/isoexec-moe-sm90/cuda13/nvidia/cu13` (headers in `include/cccl`).
- cutlass (pinned 147f5673): `/mnt/local_storage/flashmla-build/src/csrc/cutlass`. kerutils: FlashMLA `csrc/kerutils`.
  Do not vendor cutlass into the repo; reference it via `ISOEXEC_MLA_SM90_CUTLASS`.
- Build dirs: `/mnt/local_storage/isoexec-mla-sm90/build/fwd`; logs and benchmarks in
  `/mnt/local_storage/isoexec-mla-sm90/{logs,bench}`. Nothing heavy under `/home/ray/default`.
- FlashMLA is MIT-licensed; keep attribution headers on derived sources.
