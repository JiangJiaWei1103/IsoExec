# mla_sm90: deterministic absorbed MLA on SM90, derived from FlashMLA


## Target geometry (deployment-fixed)

GLM-4.7-Flash absorbed MLA: q = [q_latent 512 | q_pe 64] = 576, KV = [c_kv 512 | k_pe 64] = 576,
V = c_kv (512), h_k = 1, h_q per rank in {5, 10, 20}, bf16, page = KV tile = 64 tokens,
scale = 1/sqrt(256). Max context: a table axis (e.g. 8k, 32k, 131k, 202k).

## The numerical programs (identity; any change here is a new version)

Logical coordinates: query row r of request b sits at logical position
`p = seqused_k[b] - q_len_b + i` (right-aligned, causal). It attends keys `[0, p]`, so its border is
`p + 1`. Batch slot, packing, page ids, chunk offsets and grid are invisible to the arithmetic.

### Leaf program: one segment of KV `[a, e)` for one row

The leaf uses position-anchored FlashMLA SM90 worker arithmetic:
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
- `SEG` is deployment-fixed: table over (h_q per rank, max context), a multiple of 128. It must remain constant across calls that require identical output bits.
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
division allowed; no `--use_fast_math`, since it re-enables contraction). FMA stays off because contraction can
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

Forward (`fwd.py`, `csrc/fwd/`):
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
Autograd integration (`ops.py`):
```python
mla_sm90_attention(q_nope, q_pe, c_kv, k_pe, w_uk, w_uv, *, seq_lens, scale, seg_tokens)
# autograd; pack_latent(page=64), absorb_query/unabsorb_output (batch-invariant bmm), fwd/bwd above
```

## Backward program

The backward has no determinism requirement. It uses FA3's varlen backward
(`deterministic=False`) on the decompressed per-head basis
`Q = [q_nope | q_pe]`, `K = [W_uk c | k_pe]`, `V = W_uv c`, consuming the
forward's `y` and `lse`, with cuBLAS projection gradients. Gradients are checked
against the float64 reference. Backward execution must preserve the forward's
arithmetic contract.

## Building and tests

Set `ISOEXEC_MLA_SM90_CUTLASS` to the CUTLASS include root and configure a CUDA
toolkit compatible with PyTorch. Keep extension build caches outside the source
tree. See [tests/README.md](tests/README.md) for numerical and invariance checks.

The forward is derived from MIT-licensed DeepSeek FlashMLA; attribution and
license notices are retained in the derived sources.
