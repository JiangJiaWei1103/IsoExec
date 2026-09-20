# CPU fused AdamW: thread count, pointer alignment, and denormals

**The proposed vector/scalar-tail explanation is ruled out for the exact whole-router geometry on this host.** The installed optimizer remained bitwise equal across every tested thread count and pointer offset. This is a bounded exclusion, not an explanation or fix for the production failure.

The installed PyTorch version is `2.14.0.dev20260620+cu130`, git `7f2583984d5763eb5ffefa2e546f43feef2ddbc1`. Its CPU dispatch reports AVX2 on the AMD EPYC host. The test used CPU tensors only, with `CUDA_VISIBLE_DEVICES=''`; each result confirms `cuda_initialized=false`.

The exact pinned [CPU fused Adam source](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/aten/src/ATen/native/cpu/FusedAdamKernel.cpp#L174) has distinct vector/scalar formulas and an explicit vector FMA for the first moment. However, [parallel partitioning](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/aten/src/ATen/native/cpu/FusedAdamKernel.cpp#L285) uses 64-byte units: 16 FP32 elements. The entire router has 524,288 elements, divisible by 16. Every partition therefore has a length divisible by the AVX2 eight-float vector width, including at 24 threads; none reaches the scalar tail. Unaligned vector loads/stores handle pointer offsets without scalar prologues. Thus changing thread count or pointer alignment cannot select that scalar branch for this full tensor. This conclusion does not generalize to arbitrary partial parameter shards.

## CPU test

Identical initial FP32 parameters, gradients and Adam moments were compared using actual `torch.optim.AdamW(fused=True)`, with production learning rate 1e-6, betas 0.9/0.999, epsilon 1e-8 and weight decay 0.1. Initial Adam counter 46 approximates the failure interval. Every case ran eight consecutive updates, checking exact parameter and both-moment hashes after each update.

| Dimension | Coverage |
|---|---|
| Shape | `[256,2048]` |
| Intraop threads | 1,2,3,4,7,8,16,**24**,31,32 |
| Pointer offsets | 0,1,3,7,8,15 floats, with varied offsets among parameter/gradient/moment buffers |
| Fixtures | Ordinary gradient/moment magnitudes; deliberately subnormal second moments |
| Denormal mode | Separate processes with flushing off and on |
| Total | **240 cases ×8 updates =1,920 CPU optimizer updates** |
| Within-mode differences | **0**, for parameters and both Adam moments |

The two denormal-mode runs have matching initial-input hashes. Their ordinary fixture results also match. For the artificial subnormal fixture, toggling flushing changes second-moment bytes; parameters and first moments still match after eight updates. [PyTorch's denormal switch](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/aten/src/ATen/cpu/FlushDenormal.cpp#L13) alters the current CPU thread's floating-point control register. Historical per-thread FTZ state was not captured, so unequal worker FTZ settings remain an instrumentation gap. This test supplies no evidence that production had differing FTZ states or sufficiently tiny moments.

Evidence: [flushing-off result](/mnt/local_store/refusal-work-20260919/step13-investigation/cpu-adam-probe/ftz0-final/result.json), [flushing-on result](/mnt/local_store/refusal-work-20260919/step13-investigation/cpu-adam-probe/ftz1-final/result.json), [all off-mode cases](/mnt/local_store/refusal-work-20260919/step13-investigation/cpu-adam-probe/ftz0-final/cases.jsonl), [all on-mode cases](/mnt/local_store/refusal-work-20260919/step13-investigation/cpu-adam-probe/ftz1-final/cases.jsonl). Each final sweep took under 9 seconds excluding import startup. Earlier sweeps without 24 threads are retained separately; they are not counted in the 240 cases above.

The finalized CPU probe source is [cpu_adam_probe.py](../../../../isoexec/debug/tools/refusal_investigation/cpu_adam_probe.py). The native Megatron probe and launcher are also migrated beside it, uncommitted for parent review. Its launcher now defaults to production 24 CPU threads, whereas the completed 128-update native GPU/CPU pipeline test used 2; the separate CPU sweep above explicitly covers both settings. No new GPU test or production run was launched for this audit.
