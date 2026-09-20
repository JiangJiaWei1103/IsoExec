# Native FP32 router dW: exhaustive K1–10240 sweep

The bounded live-source sweep passed every token count K=1 through10240, with two repeats per size on all eight GPUs: **163,840 native GEMM outputs, zero cross-rank or repeat differences, zero nonfinite values**. Independent SHA256 comparison of each shape's first output also agreed across all8 ranks. Runtime was48.0–48.2seconds per rank, excluding process startup. The torchrun exited0 and GPUs were confirmed empty afterward.

This uses `isoexec/debug/tools/refusal_investigation/router_dw_probe.py`, extended with `--token-range`, `--repeats`, `--layouts`, and `--progress-interval`. Existing default shape/repeat/layout choices are preserved. Per-case JSONL streams incremental results; final JSON is written once, avoiding quadratic output rewriting during a10240-shape sweep. No model, runtime, MM-provider, optimizer, or numerical kernel source was changed.

Each dW executes the actual forward-scoped native `aten.mm.out` path from an autograd graph task. Inputs use the production router layout: `a=dlogits.T`, stride `(1,256)`; `b=x.float()`, stride `(2048,1)`; output shape `[256,2048]`, FP32. PreferredBLAS was cuBLASLt on all8 ranks, TF32 disabled, installedTorch `2.14.0.dev20260620+cu130`. There were20481 observed native calls/rank:20480 checked outputs plus one8192-token profile. Native errors terminate the probe instead of silently selecting the batch-invariant fallback. Output allocation history varies across ranks/repeats through temporary allocations.

The separate negative control uses K128 and flips one output bit on rank2. Exactlyrank2 reported one differing element in the cross-rank and repeat checks, with max absolute difference9.5367431640625e-7. Its7,474,452-byte tensor dump contains both operands, corrupted output, reference output, first output and case metadata. Independent CPU loading verified exactly one nonzero integer XOR element with value1; CUDA was not initialized by that verification. This validates this probe's detector/dump path, not a historical corruption mechanism.

## Commands and artifacts

The external launcher sources the existing environment, selects all8 GPUs explicitly, points `PYTHONPATH` at `/home/ray/default/IsoExec`, enables production forward-only MM/BMM scoping, and assigns private external dependency caches and a short temporary directory.

```bash
bash /mnt/local_store/refusal-work-20260919/step13-investigation/run-router-dw-live.sh \
  --out /mnt/local_store/refusal-work-20260919/step13-investigation/router-dw-live-all-k \
  --token-range 1 10240 --repeats 2 --layouts production --progress-interval 256

bash /mnt/local_store/refusal-work-20260919/step13-investigation/run-router-dw-live.sh \
  --out /mnt/local_store/refusal-work-20260919/step13-investigation/router-dw-live-control \
  --token-range 128 128 --repeats 2 --layouts production --inject-rank 2
```

Both artifact directories include rank JSON/JSONL records and8192-token profiler traces. The sweep has `verified-summary.json`; the control has `verified-control.json` and `fault-r2-m128-production.pt`. Adjacent `.log` files preserve startup/provider messages. Build/cache/output state remained outside the workspace.

## Interpretation limits

This found no cross-rank or two-repeat discrepancy for these native GEMMs over K1–10240 and the tested operand population. The earlier claim that this was the entire production range was incorrect: token-based microbatching packs multiple sequences, and router dW reduces across total packed tokens. Historical windows average about20,000 tokens; alignment and dummy rows give a conservative configured bound of21,504. See the [packed-shape coverage correction](packed-router-shape-coverage-audit.md). The separately sampled K16,384 case does not fill the remaining range.

Inputs are synthetic BF16-derived FP32 hidden states and sparse synthetic FP32 dlogits. This does not recreate historical gradients, Adam moment history, long-running allocation/stream history, or the full model's asynchronous execution. This sweep uses normal production strides/alignment; previous sampled tests covered rank-skewed alignment and padded leading dimensions. Neither test identifies the production step13 cause or proves it fixed.
