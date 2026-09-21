# Trainer performance fixtures

These tools compare the recorded historical trainer with a current source receipt, with update diagnostics off/on. They target the reviewed eight-GPU 35B production topology (TP4/DP2/EP8/ETP1, CPU Adam offload, 24 CPU threads). They do not launch production or manage Ray.

The NLL fixture isolates two packed teacher-forced microbatches and the native optimizer. The PPO fixture calls the actual SkyRL worker constructor, initialization, `forward_backward` and `optim_step`, including native packing, entropy/statistics transfers, allocator policies, gradient finalization, Adam/drain, scheduler and clearing. It scans the full closed recorded batch and selects complete prompt groups, rather than the first short completed requests.

PPO reference old/rollout scores are newly generated once from the historical initial checkpoint. Advantages and response-only masks are synthetic. Historical rewards, old scores, filtering, optimizer state and minibatch order are unavailable: this is actual PPO runtime timing, not historical numerical replay. Baseline alone scores the untimed reference; one complete training warmup precedes measurement in each variant. Allocator/cache histories and later MoE routes can still differ.

## Preparation and launch

Use the same pinned runtime environment as production. Both shell launchers require `ISOEXEC_PERFORMANCE_ENV`; setting only a Python interpreter is insufficient because an ambient loader path can select an incompatible cuDNN. The PPO launcher checks the actual cuDNN runtime in a CPU-only subprocess, verifies CUDA remains uninitialized and records its library mappings plus loader-path identity. The measured environment uses cuDNN 9.23.1.

Example environment (adjust the external paths for the machine):

```bash
export ISOEXEC_PERFORMANCE_ENV=/mnt/local_store/isoexec-build-clean/env.sh
source "$ISOEXEC_PERFORMANCE_ENV"
export PYTHONDONTWRITEBYTECODE=1
TOOLS=/home/ray/default/IsoExec/isoexec/debug/tools/refusal_investigation/performance
OUT=/mnt/local_store/performance-comparison
```

Existing source receipts must describe the exact frozen source bytes. Keep model weights, recorded outputs, snapshots, caches and all generated results outside the workspace. Use a fresh output per attempt. A changed runtime requires a fresh receipt. The two shared helpers are byte-identical to the measured tools, so existing frozen PPO inputs/reference remain valid; any future helper change requires freshly prepared inputs, because helper hashes are checked.

1. `prepare_performance_inputs.py --recorded-requests FILE --config FILE --old-receipt FILE --current-receipt FILE --out DIR` freezes NLL tokens/masks and three source manifests. Historical comparison deliberately requires the recorded 721-file source receipt.
2. `run_training_performance.sh --variant-manifest FILE --config FILE --input-bundle FILE --out DIR` prepares a reviewed command. Add `--execute` only after exclusive allocation of all eight GPUs. `clone_performance_cache.py --source-cache DIR --out DIR` optionally copies compatible, quiescent kernel caches into independent files; it does not prove source compatibility or original-run success.
3. `summarize_performance.py --help` describes the three-run NLL comparison report.
4. `prepare_ppo_confirmation.py --recorded-requests FILE --nll-inputs FILE --base-manifest FILE [--base-manifest FILE ...] --out DIR` freezes a 512-sample PPO fixture and exact historical SkyRL snapshot. If reusing a verified snapshot, pass `--historical-skyrl-receipt FILE`. Restoration is intentionally limited to the two known worker-check blocks and requires the original recorded hash.
5. `run_ppo_confirmation.sh --manifest FILE --inputs FILE --config FILE --out DIR --reference DIR --create-reference` prepares the historical PPO launch. After its common reference exists, current variants use the same reference path without `--create-reference`. Default is one warmup and two measured updates; `--execute` requires GPU allocation. No source file should change between prepare and execute.

The launcher defaults to preparation; all heavy work requires `--execute`. GPU preflight refuses occupied devices without stopping other processes. Kernel caches are private per output. CPU-only validation and CLI help do not initialize CUDA; PPO preparation additionally imports Torch in its compatibility subprocess, with no visible GPUs.

## Interpretation and checks

Report per-update maximum rank total wall time. PPO also records per-rank host intervals around backward and optimizer, plus the final CUDA synchronization. There is no extra synchronization between native methods or per microbatch. Do not add phase maxima from different ranks. Native Adam checks require complete owned-parameter/master/state/counter coverage and one counter advance per update.

Matching scalar losses or norms is not proof of matching gradients or weights. Separate updated trajectories can change MoE routing and timing work. A few correlated updates are not independent-run statistics, and NLL timings cannot establish full PPO or production throughput parity. Timing success does not explain the historical router mismatch or establish 50 successful production steps.

Run the small stdlib tests without worker/runtime imports:

```bash
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s "$TOOLS" -p 'test_*.py' -v
```

Tests cover input/source/loader guards, packing, exact historical restoration, complete optimizer-counter coverage, occupied-GPU refusal using mocked queries, report validation and standalone imports. Actual CUDA execution remains a separate validation step.

Both cache-copy CLIs share `cache_copy.py` for verified independent files and Triton group relocation. The tiny-smoke CLI still requires a successful refusal gate; the performance CLI still excludes the native cuBLAS helper. Neither copier authorizes modifying a live build cache or establishes source/ABI compatibility.
