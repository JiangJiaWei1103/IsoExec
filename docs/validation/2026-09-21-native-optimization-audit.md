# Native implementation audit and optimization candidates

Read-only source and completed-run audit, 2026-09-21. This audit launched no GPU jobs and changed no runtime code. The comparison used IsoExec `5c3902d8c38383213a2d1974ce3f9deb484fe481` and verl `84e014b4c2ba2ec32c9a47fb85067454f90e8e82` with the recorded integration changes. Results and source receipts are under `/mnt/local_store/isoexec-verl-9b-compare-20260920`; see [the comparison report](2026-09-21-verl-qwen35-9b-comparison.md).

## What the numerical result establishes

The enabled run independently recomputed trainer scores and found exactly equal raw logprobs for every checked sampled response token: 2,395,027 tokens across five steps. This is the actual contract. It makes a sampled logprob-difference estimator zero; it is not a measurement proving full-vocabulary distribution KL is zero. KL regularization was disabled in both runs and is a separate setting.

Native verl's `training/rollout_probs_diff_max` values were 0.116994, 0.116872, 0.126536, 0.123622, and 0.301691. Its mean differences were approximately 0.00233–0.00245. These are absolute **probability** differences at sampled tokens, after exponentiating logprobs, as implemented in `/home/ray/default/verl/verl/utils/debug/metrics.py:98–119`. They are neither raw-logprob maxima nor KL measurements. The existing summaries cannot locate which native operator first caused a difference.

## Where native performance comes from

The native implementation combines independently optimized providers; their floating-point execution is not required to be identical between training and serving.

- Native GDN training uses FLA's chunked computation; native serving selects FlashInfer prefill and specialized decode. The native trainer wiring is `/home/ray/default/verl/verl/models/transformers/qwen3_5.py:303–327`; engine selection and dispatch are in `/home/ray/default/vllm/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`. Chunked recurrence exposes token parallelism but changes floating-point evaluation relative to token-by-token recurrence.
- Native unquantized linear layers choose a backend at initialization. The ordinary default calls `torch.nn.functional.linear`; IsoExec instead owns a batch-invariant reduction. See vLLM `model_executor/layers/linear.py:167–236` and `model_executor/layers/utils.py:92–98,561–596`. Shape-dependent algorithm selection, including split-K, is not an exactness guarantee across batch shapes and tensor-parallel layouts.
- Native FA3 attention allows split heuristics; the batch-invariant setting pins one split. See vLLM `v1/attention/backends/flash_attn.py:587–600`. Different split placement changes reduction order.
- The comparison explicitly had `use_fused_kernels=false`; native fused linear/CE alternatives were not benchmarked. Native trainer and engine normalization are not automatically the same arithmetic recipe.

Native also offers a useful tuning-lifecycle example: `qwen_gdn_linear_attn.py:1081–1186` warms prefill kernels during profiling, before KV-cache allocation. Its fixed chunk size of 64 means one representative length covers those kernels' tuning geometry. Decode uses fixed parameters. That avoids first-request tuning after most memory has been reserved. It is a source-level pattern, not evidence that every native kernel is already warmed or never incurs compilation.

## What IsoExec already borrows safely

- [Attention](../../isoexec/ops/attention/varlen_backend.py) uses the faster vLLM FA3 wrapper for serving with `num_splits=1`; training retains the grad-capable Torch wrapper. The admitted implementations share the relevant reduction. Multiple splits are explicitly outside this equality claim.
- [Dense GEMM](../../isoexec/ops/mm/mm_batch_invariant.py) vendors vLLM's batch-invariant implementation, with provenance checks. Pinned cuBLASLt alternatives and output tiling have separate admission and qualification. Output tiles can change execution without changing K reduction; arbitrary library dispatch cannot be substituted on that assumption.
- [GDN](../../isoexec/ops/gdn_sm90/README.md) uses its strict recurrence for forward, then upstream FLA's faster chunked kernels for backward. Backward does not have to execute the engine's arithmetic. It must still produce valid updates, and the resulting weights must be correctly synchronized.
- [Logprobs](../../isoexec/ops/logprobs_sm90/README.md) already uses a dedicated full-row/sampled-token implementation with one declared leaf/merge recipe. Its documented microbenchmarks beat native log-softmax at the measured geometries; replacing it with ATen is not an obvious performance win or an arithmetic-preserving change.

The GDN forward tradeoff matters: its README documents a 2.7–4.6× graph-mode prefill gap against FlashInfer's chunk form in the recorded operator benchmarks. Strict recurrence is serial over tokens. Prior chunk-resynchronization and chunk-shaped decode approaches have documented costs. Therefore tuning is a supported contributor to the observed slow steps, but it is not sound to claim all remaining overhead will disappear after warming caches. These operator benchmark ratios do not directly predict an end-to-end training ratio.

The native text-only trainer also executes a dummy visual forward with zero contribution (`verl/models/transformers/qwen3_5.py:494–500`). IsoExec executes its text core. This affects the end-to-end scoring/update comparison; it is not an isolated comparison of identical operator work.

## Ranked optimization candidates

| Priority | Change | Exactness condition | Next measurement |
|---|---|---|---|
| 1 | Share tuning results across equivalent structural geometries and prewarm before training/cache reservation | Cache only execution plans; preserve precision, K reduction, architecture/toolchain compatibility and admission | Count tuning events on unseen lengths; compare cold startup and later-step time separately |
| 2 | Fuse and batch weight-digest work and its small host transfers | Preserve the exact integer hash, applied-weight coverage, version checks, source-storage lifetime and synchronization | Attribute sync time to hash, gather/export, transport, loading, refresh and verification |
| 3 | Consolidate launches, retain packed aliases and reuse admitted native wrappers/layouts | Preserve arithmetic and live-weight freshness; qualify graph and eager execution | Profile steady-state generation, then benchmark only demonstrated hot paths |
| 4 | Investigate a new shared recurrence or reduction identity | Requires a new trainer/prefill/decode/chunked/TP equality proof; not a local serving substitution | Operator prototypes and whole-model admission before any training trial |

The weight-digest candidate is concrete but unmeasured: [tensor_digest](../../isoexec/checks/weights.py) builds integer intermediates and calls `.item()` twice per tensor. [The verl sender](../../isoexec/integrations/verl/weights.py) hashes the stream, and receivers validate applied tensors. A fused device implementation and one small digest-table transfer per bucket could preserve the same integer result. The observed 6.8% synchronization timing difference does not establish how much this costs. Borrowed storage and receiver completion fences are correctness requirements, not optional diagnostic overhead.

Changing backward can change future weights and learning without inherently breaking next-step trainer/engine agreement: both sides must receive the same updated weights and share forward arithmetic. Memory corruption, stale aliases, inconsistent distributed updates, or invalid gradients remain separate failure modes. This distinction is not permission to discard existing backward correctness tests.

## Generality and qualification

Implement shared execution-plan improvements beneath model and runtime adapters. Avoid model-name checks, fixed Qwen dimensions, or a single backend's startup hook as the only path. Preserve a correct fallback for unsupported geometry. “All models and backends” is an implementation goal, not evidence of universal qualification: current operators and integrations have explicit hardware, geometry and topology envelopes.

Recommended bounded checks:

1. Exercise unseen lengths, bucket boundaries, odd packed sequence counts, partial masks, supported dtypes, and TP 1/2/4/8. Compare bits and verify cache reuse in fresh processes.
2. Exercise tiny attention-only, hybrid GDN and MoE models through supported trainer/runtime combinations. Cover full and chunked prefill, decode, eager execution and graphs.
3. Repeat the five-step comparison with separate startup/cold and steady-state results, deliberate unseen lengths after warmup, tuning-event counts and phase times normalized by actual generated tokens. A short run is not proof of a stable long-run throughput distribution.
4. Profile weight synchronization before implementing the second candidate. Keep exact score checks and applied-weight verification enabled.

No candidate requiring a changed arithmetic identity is certified by this source audit. Native provider substitution must pass the same cross-site contract as an owned implementation.
