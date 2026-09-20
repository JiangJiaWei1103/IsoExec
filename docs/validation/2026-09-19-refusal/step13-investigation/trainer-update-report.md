# Trainer update replica diagnostics

Status: implemented with 10 passing CPU tests and a passing eight-GPU native optimizer suite. This diagnostic has not established the numerical cause of the production router mismatch. It is disabled by default; `ISOEXEC_REFUSAL_UPDATES=1` enables it through the SkyRL adapter and propagated Ray environment.

## Contract and placement

The [core](../../../../isoexec/debug/refusal/trainer_update.py) compares exact hashes and finite counts without modifying numerical tensors or broadcasting reference values. Parameter attributes select trainable `isoexec_tp_replicated` tensors; names and model families play no role.

| Phase | Compared state | Interpretation of a first discrepancy |
|---|---|---|
| `before-finalize` | Complete accumulated gradients within each actual TP group. `reduce_grad_over_tp` parameters are excluded because their gradients are still partial. | Backward/accumulation already produced unequal complete replicas. |
| `after-finalize` | Native DP-owned gradient intervals, including declared TP-summed parameters, plus pre-update masters and optimizer state. | The finalization interval introduced a gradient difference, or optimizer state already disagreed before this update. |
| `after-step` | Replicated model parameters; owned masters, moments and counters; current retained CPU input gradients when freshness is established. | Distinguishes observed copied-gradient, optimizer-state/master, and resulting model-parameter discrepancies. It does not identify the exact instruction that first changed a value. |

The first two calls surround SkyRL `run_pending_grad_sync()`. The last follows IsoExec's existing optimizer completion drain and precedes `chunk.zero_grad_buffer()`. Strategy-level `optimizer.zero_grad()` has already run; the pinned HybridDeviceOptimizer retains `cpu_copy_map_grad` storage. A counter advancing exactly once, stable native owner/shard/master mappings, and matching retained-buffer shape/dtype establish current-update use through the native D2H-before-Adam ordering. An unchanged counter is explicitly `not-advanced`; its old retained gradient is not claimed as current. Unexpected counter movement or mapping changes refuse.

Full parameter coverage comes from native `buffers[*].param_index_map`; `model_param_gbuf_map` contains only locally owned parameters and cannot establish that coverage. Owned intervals come from native parameter/shard pairs and `_get_model_param_range_map`. Post-reduce-scatter bytes outside those intervals are not compared. TP1 processes are independent groups even when the default distributed world has multiple DP ranks. The current adapter targets the pinned Megatron distributed optimizer with deferred gradient reduction; overlap reduction is explicitly rejected.

For production's mixed FP32/BF16 parameters, precision-aware BF16 shards map to FP32 CPU masters. The retained CPU gradient has the master's dtype. HybridDeviceOptimizer republishes suboptimizer state keyed by the original GPU shard after each step; lazy initial state is supported. Source review found no additional incompatibility in the PP1 production call order. The native eight-GPU suite below verified this mapping and the BF16-to-FP32 master/retained-gradient path directly.

## Persistence and failure behavior

All trainer ranks exchange metadata before returning to a numerical operation. A disagreement or nonfinite tensor causes all participating replicas, including the reference rank, to save actual conflicting tensor tiles. Receipts include parameter/state layouts, owner intervals, TP membership, sync version, optimizer update ordinal, hashes and dump-versus-capture agreement. Disk/dump failures remain visible and do not replace the numerical refusal; surviving receipts record peer metadata-write errors.

Artifacts live under external `.trainer/rank…/update<N>/` directories, alongside sync step directories. Clean retention keeps current and previous optimizer windows; mismatch directories are retained. Existing trainer receipts attach the latest update receipt and artifact directory. No full model or optimizer checkpoint is written on clean updates.

## CPU validation

[Tests](../../../../isoexec/debug/refusal/tests/test_trainer_update.py): **10 passed in 3.53 seconds** with CUDA disabled and all temporary state external. Ruff and `git diff --check` passed.

Coverage includes complete/partial/sharded selection; native owned subranges and selected-but-nonowned parameters; lazy scalar Adam state; unchanged-counter stale-buffer exclusion; changed owner/master rejection; empty/missing coverage; bounded noncontiguous hashing; scalar hashing; output-path refusal; phase ordering and retention. One real two-process Gloo suite exercises ten scenarios: clean replicas, TP1 independent data shards, gradient corruption, identical NaNs, post-finalization owned-gradient corruption, moment corruption, missing-name/shape mismatches, a one-rank tensor dump failure, and a one-rank metadata-write failure. All fault cases coordinate refusal, and successfully written tensor dumps reproduce their captured hashes.

These CPU fixtures reproduce the pinned optimizer interfaces; the separate native CUDA suite below exercises the installed optimizer itself.

## Native eight-GPU validation

[Probe](../../../../isoexec/debug/tools/refusal_investigation/trainer_update_probe.py): **passed, torchrun exit 0**, with all eight GPUs subsequently confirmed empty. The probe uses production TP4/DP2/EP8/ETP1, all40 FP32 routers of shape `[256,2048]`, exact native FP32 buffer geometry and router1 ownership, native distributed gradient finalization, mixed-dtype clipping, and precision-aware CPU-offloaded fused AdamW. Small dense/expert BF16 carriers exercise chained optimizer paths. A2048-element BF16 TP-replicated carrier declares `reduce_grad_over_tp`; unequal TP-local partial gradients are correctly excluded before finalization and summed by the actual native finalize hook.

Fresh unaudited and audited cases each perform two controlled updates. **All model parameters and the selected replicated parameters' owned masters, moments, counters and retained CPU gradients match byte for byte with auditing on versus off.** This does not claim comparison of the unrelated dense/expert carriers' optimizer moments. Native HDO `state[GPU shard]` was asserted to be the exact dictionary exposed as `CPU optimizer.state[CPU master]`. The BF16 carrier is wholly owned by DP-rank1 (global ranks4–7), with BF16 GPU shard, FP32 CPU master, FP32 retained gradient, and state keys `exp_avg`, `exp_avg_sq`, `master_param`, `step`.

Six independent fresh fault cases first complete a clean warmup update, then flip one FP32 bit at update2:

| Corrupted value | Rank | Expected refusal phase |
|---|---:|---|
| Complete router1 gradient | 2 | before-finalize |
| Owned router1 reduced gradient | 6 | after-finalize |
| Retained router1 CPU input gradient | 6 | after-step |
| Router1 CPU `exp_avg` | 6 | after-step |
| Finished router1 model copy | 2 | after-step |
| BF16 carrier's retained FP32 CPU input gradient | 6 | after-step |

Every case caused **all8 ranks to refuse at the intended phase**. The planted rank loaded its actual mismatch dump and verified byte-for-byte equality with the corrupted tensor, plus dump/capture hash agreement. CPU-input gradient faults were planted after the optimizer update; they validate detection and preservation of retained-gradient corruption, not its propagation through Adam. Model-copy faults were likewise planted after the existing completion drain.

Artifacts: `/mnt/local_store/refusal-work-20260919/step13-investigation/trainer-update-native-v1/`, with per-case/per-rank setup/results, native receipts and tensor dumps under `receipts/`, and `verified-summary.json`. The adjacent `.log` and external `run-trainer-update-probe.sh` preserve the launch. The probe (with subsequent argument-validation-only hardening) and audited module are also copied into that artifact directory. All caches, tensors and generated outputs stayed external.

The source launcher delegates the existing optimizer launcher, which resolves the repository root and configures external private caches. Reproduce with a fresh output directory:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
OPTIMIZER_PROBE_OUT=/mnt/local_store/refusal-tests/trainer-update-new \
bash isoexec/debug/tools/refusal_investigation/run_trainer_update_probe.sh
```

`OPTIMIZER_PROBE_CONFIG` selects the existing production configuration JSON; `ISOEXEC_PROBE_SOURCE_ROOT` optionally selects a source snapshot. The default is the current repository and two updates per case. No production job is launched by this probe.

## Timing and causal limits

Hashing and finite checks are batched with bounded scratch; clean paths retain metadata rather than full copies. CPU state scans, device-result transfers and rank rendezvous add synchronization and can alter race probability. The native probe measured complete audit calls, including metadata persistence and collective rendezvous. Median wall times across eight ranks on the second update were:

| Boundary | Median | Maximum |
|---|---:|---:|
| before-finalize | 17.1ms | 17.4ms |
| after-finalize | 608.0ms | 609.6ms |
| after-step | 755.8ms | 759.6ms |

The three measured median boundary costs sum to about1.38seconds per optimizer update for the production router geometry plus the small BF16 carrier. First-use before-finalize cost was1.24seconds, while first-update after-finalize was193.7ms with initially empty Adam state. Whole two-update cases took3.110seconds unaudited and3.723seconds audited (rank medians), but this sequential comparison contains unequal first-use costs and must not be interpreted as steady-state net overhead. These timings do not substitute for full-production throughput measurement. The 40 production routers alone contribute 80 MiB of full gradients per rank; owned state is smaller by the DP partition but includes multiple moment/master arrays.

A clean diagnostic run is evidence about the instrumented workload. Equality does not prove correctness when replicas share the same error, and endpoint hashes do not observe a transient fault that disappears between checks. Saved mismatch tensors localize update boundaries; they are not a complete backward replay bundle with historical activations, PPO inputs and all optimizer state.
