# gdn_sm90 measured performance (H100, 2026-09-17)

Produced by `bench_gdn_isoexec_vs_vllm.py --sm90 --sites gdn.core` on GPU 1 of the shared node, the same
methodology as the 2026-09-17 GDN baseline: CUDA events, 5 warmup calls then the mean of 20 timed calls on
identical inputs, both eager and CUDA-graph, with the three arms fed the same tensors.

* **sm90** — this family (`gdn_sm90`): prep + regroup + recurrence + output scatter (4 launches for
  prefill/trainer, 1 for decode), including its workspace allocations.
* **native** — what vLLM 0.22.1rc1.dev436 runs on SM90: `fused_recurrent_gated_delta_rule_packed_decode`
  for decode, `fused_post_conv_prep` + FlashInfer `chunk_gated_delta_rule` for prefill and trainer
  forward, upstream FLA `chunk_gated_delta_rule` (Triton) for trainer fwd+bwd.
* **IsoExec** — the current production chain (`GDN_KERNEL=cpr`, `GDN_NATIVE_KERNELS=1`, CPR forward,
  FLA backward). Its decode number excludes the `gdn.cpr:boundary_resync` pass it needs every 64 tokens
  (0.88-1.7 ms per 64 steps, host-driven), which this family does not have at all.

`close` is the bench's numerical agreement of sm90 vs native (`max|diff| <= 2e-3 + 2e-2*max|ref|`) on the
output and the updated state. Run-to-run spread over three repeat runs of the 35B model was under 3% for
every graph row and under 10% for the eager fwd+bwd rows; two outliers of ~30% were seen
(`prefill T=10240` eager, `train_fwd T=20480` graph), so treat single rows as ±10%.

Trainer `train_fwd_bwd` has no graph column: the backward calls FLA's Triton kernels, which do host work
(`cu_seqlens` on the host for chunk indices), exactly as the native and current-IsoExec arms do.

| model | site | phase | shape | eager: sm90 / native / IsoExec | sm90/nat | sm90/iso | graph: sm90 / native / IsoExec | sm90/nat | sm90/iso | close |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=1 hk=2 hv=4 D=1024 | 0.077 / 0.073 / 0.202 | 1.05x | 0.38x | 0.005 / 0.004 / 0.005 | 1.07x | 0.94x | True |
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=8 hk=2 hv=4 D=1024 | 0.071 / 0.071 / 0.188 | 1.00x | 0.38x | 0.005 / 0.005 / 0.006 | 1.09x | 0.97x | True |
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=32 hk=2 hv=4 D=1024 | 0.070 / 0.072 / 0.191 | 0.97x | 0.36x | 0.008 / 0.007 / 0.008 | 1.08x | 0.95x | True |
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=64 hk=2 hv=4 D=1024 | 0.072 / 0.072 / 0.187 | 1.00x | 0.39x | 0.011 / 0.010 / 0.013 | 1.14x | 0.87x | True |
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=128 hk=2 hv=4 D=1024 | 0.076 / 0.071 / 0.190 | 1.06x | 0.40x | 0.024 / 0.019 / 0.024 | 1.24x | 1.00x | True |
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=256 hk=2 hv=4 D=1024 | 0.077 / 0.078 / 0.193 | 0.99x | 0.40x | 0.055 / 0.050 / 0.055 | 1.10x | 1.00x | True |
| Qwen3.5-35B-A3B | gdn.core:decode | decode | N=512 hk=2 hv=4 D=1024 | 0.110 / 0.102 / 0.204 | 1.08x | 0.54x | 0.103 / 0.095 / 0.103 | 1.09x | 1.00x | True |
| Qwen3.5-35B-A3B | gdn.core:prefill | prefill | T=2048 1x2048 hk=2 hv=4 D=1024 | 0.330 / 0.324 / 0.931 | 1.02x | 0.35x | 0.323 / 0.118 / 0.232 | 2.74x | 1.39x | True |
| Qwen3.5-35B-A3B | gdn.core:prefill | prefill | T=4096 2x2048 hk=2 hv=4 D=1024 | 0.365 / 0.316 / 0.900 | 1.15x | 0.41x | 0.354 / 0.123 / 0.386 | 2.87x | 0.92x | True |
| Qwen3.5-35B-A3B | gdn.core:prefill | prefill | T=10240 5x2048 hk=2 hv=4 D=1024 | 0.593 / 0.315 / 0.941 | 1.88x | 0.63x | 0.584 / 0.136 / 0.750 | 4.28x | 0.78x | True |
| Qwen3.5-35B-A3B | gdn.core:cpr | train_fwd | T=2048 [2048] hk=4 hv=8 D=2048 | 0.362 / 0.251 / 0.964 | 1.44x | 0.38x | 0.353 / 0.117 / 0.426 | 3.00x | 0.83x | True |
| Qwen3.5-35B-A3B | gdn.core:cpr | train_fwd_bwd | T=2048 [2048] hk=4 hv=8 D=2048 | 3.236 / 2.643 / 3.758 | 1.22x | 0.86x | - / - / 0.960 | - | - | True |
| Qwen3.5-35B-A3B | gdn.core:cpr | train_fwd | T=8192 [3100, 1900, 2600, 592] hk=4 hv=8 D=2048 | 1.045 / 0.252 / 1.235 | 4.15x | 0.85x | 0.823 / 0.185 / 1.183 | 4.45x | 0.70x | True |
| Qwen3.5-35B-A3B | gdn.core:cpr | train_fwd_bwd | T=8192 [3100, 1900, 2600, 592] hk=4 hv=8 D=2048 | 3.835 / 3.496 / 4.371 | 1.10x | 0.88x | - / - / 2.597 | - | - | True |
| Qwen3.5-35B-A3B | gdn.core:cpr | train_fwd | T=20480 [10240, 5900, 3100, 1240] hk=4 hv=8 D=2048 | 1.977 / 0.574 / 2.932 | 3.45x | 0.67x | 2.004 / 0.562 / 2.893 | 3.56x | 0.69x | True |
| Qwen3.5-35B-A3B | gdn.core:cpr | train_fwd_bwd | T=20480 [10240, 5900, 3100, 1240] hk=4 hv=8 D=2048 | 5.460 / 3.270 / 6.591 | 1.67x | 0.83x | - / - / 6.398 | - | - | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=1 hk=2 hv=4 D=1024 | 0.068 / 0.070 / 0.192 | 0.97x | 0.35x | 0.005 / 0.004 / 0.005 | 1.07x | 0.94x | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=8 hk=2 hv=4 D=1024 | 0.067 / 0.067 / 0.183 | 1.00x | 0.37x | 0.005 / 0.005 / 0.006 | 1.08x | 0.96x | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=32 hk=2 hv=4 D=1024 | 0.067 / 0.070 / 0.181 | 0.96x | 0.37x | 0.008 / 0.007 / 0.008 | 1.06x | 0.93x | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=64 hk=2 hv=4 D=1024 | 0.067 / 0.067 / 0.185 | 1.00x | 0.36x | 0.011 / 0.010 / 0.013 | 1.15x | 0.87x | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=128 hk=2 hv=4 D=1024 | 0.072 / 0.077 / 0.180 | 0.93x | 0.40x | 0.024 / 0.019 / 0.024 | 1.24x | 1.00x | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=256 hk=2 hv=4 D=1024 | 0.074 / 0.073 / 0.188 | 1.02x | 0.39x | 0.055 / 0.050 / 0.055 | 1.10x | 1.00x | True |
| Qwen3.5-9B | gdn.core:decode | decode | N=512 hk=2 hv=4 D=1024 | 0.110 / 0.102 / 0.194 | 1.08x | 0.57x | 0.103 / 0.095 / 0.103 | 1.09x | 1.00x | True |
| Qwen3.5-9B | gdn.core:prefill | prefill | T=2048 1x2048 hk=2 hv=4 D=1024 | 0.329 / 0.321 / 0.761 | 1.02x | 0.43x | 0.321 / 0.117 / 0.403 | 2.75x | 0.80x | True |
| Qwen3.5-9B | gdn.core:prefill | prefill | T=4096 2x2048 hk=2 hv=4 D=1024 | 0.362 / 0.300 / 0.870 | 1.20x | 0.42x | 0.354 / 0.123 / 0.385 | 2.88x | 0.92x | True |
| Qwen3.5-9B | gdn.core:prefill | prefill | T=10240 5x2048 hk=2 hv=4 D=1024 | 0.597 / 0.300 / 0.894 | 1.99x | 0.67x | 0.588 / 0.136 / 0.755 | 4.31x | 0.78x | True |
| Qwen3.5-9B | gdn.core:cpr | train_fwd | T=2048 [2048] hk=4 hv=8 D=2048 | 0.361 / 0.242 / 0.919 | 1.49x | 0.39x | 0.353 / 0.117 / 0.426 | 3.02x | 0.83x | True |
| Qwen3.5-9B | gdn.core:cpr | train_fwd_bwd | T=2048 [2048] hk=4 hv=8 D=2048 | 3.273 / 2.882 / 3.982 | 1.14x | 0.82x | - / - / 0.946 | - | - | True |
| Qwen3.5-9B | gdn.core:cpr | train_fwd | T=8192 [3100, 1900, 2600, 592] hk=4 hv=8 D=2048 | 0.839 / 0.248 / 1.244 | 3.38x | 0.67x | 0.828 / 0.185 / 1.191 | 4.47x | 0.70x | True |
| Qwen3.5-9B | gdn.core:cpr | train_fwd_bwd | T=8192 [3100, 1900, 2600, 592] hk=4 hv=8 D=2048 | 4.016 / 3.185 / 4.269 | 1.26x | 0.94x | - / - / 2.603 | - | - | True |
| Qwen3.5-9B | gdn.core:cpr | train_fwd | T=20480 [10240, 5900, 3100, 1240] hk=4 hv=8 D=2048 | 2.032 / 0.575 / 2.930 | 3.53x | 0.69x | 2.019 / 0.568 / 2.891 | 3.55x | 0.70x | True |
| Qwen3.5-9B | gdn.core:cpr | train_fwd_bwd | T=20480 [10240, 5900, 3100, 1240] hk=4 hv=8 D=2048 | 5.594 / 3.167 / 6.647 | 1.77x | 0.84x | - / - / 6.403 | - | - | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=1 hk=2 hv=6 D=1280 | 0.073 / 0.074 / 0.200 | 1.00x | 0.37x | 0.005 / 0.005 / 0.005 | 1.07x | 0.97x | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=8 hk=2 hv=6 D=1280 | 0.069 / 0.069 / 0.193 | 0.99x | 0.36x | 0.007 / 0.005 / 0.006 | 1.34x | 1.24x | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=32 hk=2 hv=6 D=1280 | 0.071 / 0.074 / 0.193 | 0.96x | 0.36x | 0.011 / 0.009 / 0.010 | 1.26x | 1.13x | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=64 hk=2 hv=6 D=1280 | 0.073 / 0.073 / 0.191 | 0.99x | 0.38x | 0.016 / 0.015 / 0.016 | 1.10x | 0.98x | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=128 hk=2 hv=6 D=1280 | 0.079 / 0.084 / 0.191 | 0.94x | 0.41x | 0.043 / 0.039 / 0.041 | 1.10x | 1.04x | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=256 hk=2 hv=6 D=1280 | 0.086 / 0.085 / 0.203 | 1.02x | 0.42x | 0.079 / 0.072 / 0.075 | 1.10x | 1.06x | True |
| Qwen3.6-27B | gdn.core:decode | decode | N=512 hk=2 hv=6 D=1280 | 0.158 / 0.147 / 0.210 | 1.08x | 0.75x | 0.151 / 0.140 / 0.143 | 1.08x | 1.06x | True |
| Qwen3.6-27B | gdn.core:prefill | prefill | T=2048 1x2048 hk=2 hv=6 D=1280 | 0.352 / 0.313 / 0.926 | 1.12x | 0.38x | 0.344 / 0.123 / 0.272 | 2.80x | 1.27x | True |
| Qwen3.6-27B | gdn.core:prefill | prefill | T=4096 2x2048 hk=2 hv=6 D=1280 | 0.408 / 0.315 / 0.916 | 1.29x | 0.45x | 0.399 / 0.124 / 0.443 | 3.21x | 0.90x | True |
| Qwen3.6-27B | gdn.core:prefill | prefill | T=10240 5x2048 hk=2 hv=6 D=1280 | 0.650 / 0.314 / 1.062 | 2.07x | 0.61x | 0.641 / 0.140 / 1.003 | 4.59x | 0.64x | True |
| Qwen3.6-27B | gdn.core:cpr | train_fwd | T=2048 [2048] hk=4 hv=12 D=2560 | 0.407 / 0.246 / 0.972 | 1.65x | 0.42x | 0.399 / 0.118 / 0.510 | 3.38x | 0.78x | True |
| Qwen3.6-27B | gdn.core:cpr | train_fwd_bwd | T=2048 [2048] hk=4 hv=12 D=2560 | 3.287 / 2.857 / 3.996 | 1.15x | 0.82x | - / - / 1.157 | - | - | True |
| Qwen3.6-27B | gdn.core:cpr | train_fwd | T=8192 [3100, 1900, 2600, 592] hk=4 hv=12 D=2560 | 1.207 / 0.256 / 1.760 | 4.71x | 0.69x | 1.197 / 0.191 / 1.708 | 6.27x | 0.70x | True |
| Qwen3.6-27B | gdn.core:cpr | train_fwd_bwd | T=8192 [3100, 1900, 2600, 592] hk=4 hv=12 D=2560 | 4.237 / 3.350 / 4.321 | 1.26x | 0.98x | - / - / 3.818 | - | - | True |
| Qwen3.6-27B | gdn.core:cpr | train_fwd | T=20480 [10240, 5900, 3100, 1240] hk=4 hv=12 D=2560 | 2.941 / 0.587 / 4.247 | 5.01x | 0.69x | 2.938 / 0.574 / 4.178 | 5.12x | 0.70x | True |
| Qwen3.6-27B | gdn.core:cpr | train_fwd_bwd | T=20480 [10240, 5900, 3100, 1240] hk=4 hv=12 D=2560 | 6.339 / 2.931 / 9.348 | 2.16x | 0.68x | - / - / 9.098 | - | - | True |

## Reading the table

* **Decode** (the RL-dominant phase): eager 0.93-1.08× native and 0.35-0.75× the current chain (the whole
  step is one launch — no split, no prep, no buffer scatter); graph 1.06-1.34× native and 0.87-1.24× the
  current chain, and **no resync** — the current chain's extra 0.88-1.7 ms per 64 decode steps per layer
  disappears.
* **Prefill**: eager 1.02-2.07× native, 0.35-0.67× the current chain. Graph 2.7-4.6× native and
  0.64-1.39× the current chain. This is where the determinism tax lives: FlashInfer's chunked WY form
  does the same work with tensor cores and no serial token chain.
* **Trainer forward**: 3.0-6.3× native (graph), 0.69-0.85× the current chain.
* **Trainer fwd+bwd**: 1.10-2.16× native (FLA fwd+bwd), 0.68-0.98× the current chain. The forward is the
  deterministic part; the backward is FLA's own chunked kernels.
* 27B (`hv=6` at engine TP8, `hv=12` at trainer TP4) runs everywhere. The current chain crashes at
  `gdn.layer:decode_step` on this geometry (`cpr scatter: HV=6 must be a power of 2`); nothing in this
  family cares about powers of two.

## Execution-plan sweep

`plan_sweep.txt` in the log directory is the (rows per lane, window, lanes per row) sweep over the exact
production shapes that `ops.choose_plan` encodes; the shipped table picks the measured optimum in all 12
cases. Every plan is bitwise identical (`tests/test_sm90_gpu.py::test_prefill_execution_plans_agree`).
