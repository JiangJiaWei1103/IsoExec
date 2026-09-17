# Qwen TP8 tuning and qualification

Measured on 2026-09-15 with H100 80GB HBM3, PyTorch
`2.14.0.dev20260620+cu130`, vLLM `0.22.1rc1.dev436+g6f573f486`, and CUDA
13.0.88. Qwen geometry: 256 experts, hidden width 2048, local intermediate
width 64, top-k 8, one local K leaf. These are MoE measurements, not complete
DAPO step times. Production remained stopped during tuning.

## Matched local comparison

Same idle GPU, weights, inputs, routing IDs and probabilities. Each backend ran
in a separate process. CUDA graphs used 30 rounds of 20 replays; the table shows
median microseconds. Native vLLM Triton was retuned over ten configurations for
each batch size. Its arithmetic is not IsoExec's numerical contract; equality
is checked against the preceding IsoExec implementation, not against native.

| Tokens | Tuned SM90 | Native Triton | Native / SM90 |
|---:|---:|---:|---:|
| 1 | 17.37 | 16.84 | 0.97x |
| 8 | 27.30 | 35.64 | 1.31x |
| 32 | 61.88 | 68.57 | 1.11x |
| 128 | 93.47 | 92.42 | 0.99x |
| 512 | 107.69 | 116.28 | 1.08x |
| 2048 | 176.17 | 187.35 | 1.06x |

The geometric-mean speedup over these native configurations is 1.081x. This
does not establish superiority over every native backend, model, shape or
hardware generation. The timed region includes route metadata, dispatch,
FC1/activation/probabilities, FC2 and the ordered expert fold. Router projection,
top-k selection, shared experts, weight preparation and communication are excluded.

Reproduce with `tools/benchmark_native_moe.py --backend sm90` and
`--backend triton --tune-triton`, using `--cases qwen_tp8 --rounds 30 --repeats 20`.
Raw results, input/weight digests, native configurations, and samples are in
`/mnt/local_store/isoexec-moe-sm90/tp8-tuning/paired-final/`.

## Actual eight-GPU owner path

`tests/benchmark_tp8.py` exercises the production `make_expert_reduce` and owner
combine, including the fixed rank tree and communication. Both arms use the same
owner code and graph settings. The baseline uses the pre-tuning CUDA extension
and materialized prologue. The metric is the maximum, across all eight ranks,
of each rank's median graph time in microseconds.

| Tokens | Before | Tuned | Time reduction |
|---:|---:|---:|---:|
| 1 | 51.84 | 34.38 | 33.7% |
| 8 | 65.15 | 43.56 | 33.1% |
| 32 | 90.77 | 76.42 | 15.8% |
| 128 | 131.25 | 116.30 | 11.4% |
| 512 | 210.81 | 179.91 | 14.7% |
| 2048 | 567.13 | 424.16 | 25.2% |

Every rank matched the saved baseline output bit patterns at every size; graph
replay matched eager execution. All six owner geometries were admitted, with no
rejections, fallbacks or capture skips. Shared experts and router projection/top-k
remain outside this benchmark. These gains cannot be substituted for measured
generation, scoring or training step gains.

Artifacts: `tp8-baseline.jsonl`, `tp8-final.jsonl`, and `tp8-reference.pt` under
`/mnt/local_store/isoexec-moe-sm90/tp8-tuning/`.

## Dispatches and arithmetic

The previous kernels remain available for other shapes and multi-leaf FC2.
The selected additions are:

- FC1 with 2048 input channels and 64 intermediate channels: K staging in
  groups of four 64-wide tiles for at most 64 routed rows, two tiles for at most
  256 routed rows, and the existing fine pipeline for larger populations.
- The inference path reads token rows directly through the route index into
  shared memory. This removes the expanded activation buffer. It currently
  applies through the BM64 regime; larger shapes retain the existing path.
- Small routing plans fuse stable integer ordering, probability copies,
  offsets, tile descriptors and inverse maps into one kernel. Larger integrated
  routes retain the established stable index builder.
- K64 single-leaf FC2 uses 128-column output tiles and one operand stage.
  Larger row tiles transpose their accumulator layout through shared memory
  before vector stores. Small row tiles use direct stores.
- Single-leaf roots can be stored in operand dtype without losing information.
  `fc2` still returns FP32. `fc2_compact_root` is explicit, and the unified
  expert seam defaults to FP32. Only an opted-in deferred ETP consumer requests
  compact BF16 roots, which it widens before the rank tree. An ordinary BF16
  combine is not interchangeable: it may round after each addition.

All GEMMs retain ascending k16 WGMMA atoms. FC2 rounds each logical leaf before
the same balanced FP32 tree; it stores the root, never an array of leaves.
Pipeline depth, row tile and storage choices do not change those operations.

Fifteen recorded tuning rounds rejected wider tiles that regressed,
and a standalone gather rewrite that produced no improvement. Full experiment
logs and pre-tuning sources are retained in the external tuning directory.

## Correctness

`test_tp8.py` adds bit-pattern comparisons across the new dispatches, graph
replay with changing routes, duplicate routes for the standalone API, empty and
multi-block plans, output tails and unaligned output views, compact-root
widening, and backward connectivity. The existing primitive and integration
tests also run unchanged.

The new backward test exposed a pre-existing missing input-gradient edge in
the unified dense routing prologue. That prologue now uses its existing
`_FusedPermuteGather` autograd wrapper when activations require gradients.
The forward gather is unchanged; its ordered backward reconnects the input.

Detailed validation and source hashes are recorded in `tp8_qualification.json`.
The older `qualification.json` continues to identify its earlier source snapshot.

## Production validation

The 2026-09-16 native SkyRL run
[`tgt13n9f`](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/tgt13n9f)
completed five DAPO steps before being stopped on request. All five had exactly
zero pre-update trainer/inference log-probability mismatch. Training used
TP4/EP8/DP2 with expert TP1; inference used TP8 and `FULL_DECODE_ONLY` CUDA graphs.
The workload matched native baseline `dpkax8ti`; runtime differences included
the multiprocessing inference executor and disabled GDN prefix caching.

Times below are mean seconds per step over steps 1–5. Normalized overhead is
`(sum(time) / sum(generated tokens)) / native - 1`. Average response lengths
were 5,742.7 tokens for native, 5,797.6 for this run, and 5,739.2 for `hel50ue5`.

| Phase | Native `dpkax8ti` | SM90 `tgt13n9f` | `hel50ue5` | SM90 normalized overhead | Hel normalized overhead |
|---|---:|---:|---:|---:|---:|
| Generate | 834.6 | 1,063.9 | 1,008.6 | +26.3% | +20.9% |
| Train | 732.4 | 705.3 | 857.4 | -4.6% | +17.1% |
| Score | 166.0 | 203.8 | 231.0 | +21.6% | +39.3% |
| Weight sync | 25.2 | 31.8 | 22.8 | +24.9% | -9.3% |
| Total step | 1,765.6 | 2,013.4 | 2,128.7 | +13.0% | +20.6% |

Raw total-step overhead was +14.0% for this run and +20.6% for `hel50ue5`.
These are whole-stack comparisons, not isolated kernel speedups. Normalization
is approximate: prompt work and fixed costs, especially weight synchronization,
do not scale with generated tokens. Total-step time includes smaller phases
omitted from the table. Historical qualification JSON files retain the hashes
and scope of their original source snapshots, before this documentation cleanup.
