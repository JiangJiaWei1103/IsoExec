# logprobs_sm90 v1 gates

```bash
source /mnt/local_storage/isoexec-build-clean/env.sh
CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. $PY isoexec/ops/logprobs/logprobs_sm90/tests/test_logprobs_sm90_gpu.py
PYTHONPATH=. $PY isoexec/ops/logprobs/logprobs_sm90/tests/test_contract_cpu.py
```

| Claim | Test |
|---|---|
| Accuracy vs float64 (random, temperature, adversarially sorted rows that rescale at every column) | `test_accuracy_vs_float64` |
| Row invariance for N = 1..513 at arbitrary positions; trainer sampled == engine full row gathered at the target; strided/3-D views; bf16 input == widened fp32 | `test_row_batch_and_view_invariance` |
| TP invariance: per-rank leaf states at tp = 2, 4, 8 + exact owner gather == world-1 sampled == engine full row (3 production vocabularies, a masked leaf, an invalid target) | `test_tp_shard_invariance` |
| Hazards: -inf masks and empty leaves, all-tied rows, subnormal logits, NaN / +inf / all -inf rows, 1e4 spreads, 3e38 logits, signed zeros; every hazard row is row-invariant bit for bit | `test_hazards` |
| CUDA graph replay == eager with changing logits and temperature tensor; forward and backward free of host syncs | `test_cuda_graph_and_no_host_sync` |
| Backward vs float64 autograd (fp32, bf16, ignored targets) and shard-local VJP == slice of the full VJP | `test_backward_vs_float64` |
| Zero rows (forward + autograd), unsupported vocabulary refused | `test_degenerate` |
| Standalone registration, geometry support table, CPU refusal / adapter decline | `test_contract_cpu.py` |
| No adapter reference evaluation or additional collectives across 513 calls; counters, temperature, autograd and declines preserved; V1 hook resolves adapters at call time | `test_adapter_cpu.py` |

The TP test emulates ranks in one process (only GPU 5 was available): each rank's leaf-state kernel runs on
its own contiguous shard and the collectives are replaced by their exact byte semantics (`all_gather`
concatenation, `-0.0`-filled owner sum). A multi-process NCCL run is not part of this battery.
