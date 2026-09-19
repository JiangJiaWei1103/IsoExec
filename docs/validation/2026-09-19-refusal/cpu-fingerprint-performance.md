# CPU fingerprint performance

The CPU weight/state fingerprint repeatedly constructed the same chunk-index
coefficients and multiplied every byte by constants before reducing. Cache the
immutable coefficients and multiply the reduced sums instead. Distributivity
modulo `2**64` preserves both hash lanes, chunk boundaries and full receipt bytes.
CUDA hashing and the tensors/checks selected by diagnostics are unchanged.

The external candidate passed 24 CPU differential cases against the original
implementation and 24 H100 CPU/CUDA equivalence cases, including full chunks,
tails, raw floating-point bits, overflow, noncontiguous tensors and chunk-index
resets. Every fingerprint dictionary and serialized JSON matched. A planted
single-bit flip was detected in the correct chunk by all four paths.

An alternating, six-repeat, single-process CPU benchmark used recorded rank-0
update-8 tensor names/shapes/dtypes with synthetic bytes:

| Population | Bytes | Original median | Optimized median |
| --- | ---: | ---: | ---: |
| After finalize, 530 tensors | 169,843,112 | 0.519956 s | 0.208235 s |
| After step, 636 tensors | 212,303,784 | 0.646295 s | 0.259928 s |

This saves 0.698 seconds across these two local hash populations. It does not
measure eight-rank contention, finite checks, exchanges, persistence, optimizer
work or whole-step throughput. It cannot explain the entire observed production
slowdown. The original alias/storage layout was not reconstructed in this CPU
microbenchmark.

Evidence: `/mnt/local_store/refusal-work-20260919/cpu-hash-candidate/`, especially
`VALIDATION.md`, `benchmark-results.json` and `gpu-parity-results.json`. All GPU
work used private external caches; GPU 0 was released after validation.
