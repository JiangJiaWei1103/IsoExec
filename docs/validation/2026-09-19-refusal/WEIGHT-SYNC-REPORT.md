# Weight-sync investigation — 2026-09-19

The corrected long test completed all 52 cycles with exit code 0: two positive controls followed by 50 uninjected cycles. All eight GPU processes exited; nvidia-smi showed no compute processes before the next test started.

| Cycles | Logical mismatches | Packed expert mismatches | Packed projection mismatches |
|---|---:|---:|---:|
| 0: engine bit before verify | 1 per rank, 8 total | 1 per rank, 8 total | 0 |
| 1: trainer bits before extraction | 8 on engine rank 0; 0 elsewhere | 8 on rank 0; 0 elsewhere | 0 |
| 2–51: uninjected | 0 in every cycle and rank | 0 in every cycle and rank | 0 in every cycle and rank |

Both controls produced single-bit, 1-ULP differences. In cycle 1, the eight source expert fragments correctly routed to engine rank 0; expecting one mismatch on every destination would be wrong.

Every cycle and rank compared 32,189 logical tensors, 41 packed expert layers, and 41 packed projection sites, including GDN. Packed fallback count stayed zero, and all eight sync epochs matched cycle + 1. The uninjected portion performed 12,875,600 logical tensor/rank comparisons. See [all 52 cycles](sync52_level2-per-cycle.tsv) and [all 416 rank/cycle records](/mnt/local_storage/refusal-work-20260919/sync52_level2-per-rank.json).

The lifecycle uses actual production level 2: snapshot 123 registered non-CPR buffers on CPU, discard weights and dummy KV through CuMem, wake weights, restore and clear the snapshot once, perform fresh sync, wake KV, and verify. The earlier external sync24 used level 1, had only 22 uninjected cycles, and checked 11 projection sites; it did not clear this lifecycle.

`verify_after_wake` accepted the unsampled post-apply engine corruption on all eight ranks. It checks only eight fixed witness tensors. A separate controlled CPU test rejected corruption in a sampled tensor but accepted an unsampled one. The check therefore has a confirmed coverage gap; it is not completely blind to resident weights. The original smoke flipped after verify and could not establish this finding.

The original production mismatch was not reproduced. This soak models transport buffer shape in one process per GPU; it does not exercise interprocess CUDA-IPC handle lifetime or generation. Separate real SkyRL IPC and GPU replay tests are required. These results do not establish a root cause or rule out rarer collective, hardware, or lifecycle failures.
