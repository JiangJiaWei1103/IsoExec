# Fresh-machine environment

Resolve `/mnt/local_store` before starting. It must be writable and have room for
the CUDA environments, model downloads, and compilation caches. Source remains in
the workspace. The bootstrap never starts or stops Ray.

```sh
python IsoExec/tools/bootstrap_env.py \
  --sglang-source /home/ray/default/sglang \
  --verl-source /home/ray/default/verl \
  --skyrl-source /home/ray/default/SkyRL-IsoExec-Standalone
source /mnt/local_store/isoexec-bringup/env.sh
```

Use Python 3.12 and `uv`. The script creates an isolated environment, downloads
the five numerical wheels, and verifies every SHA256 against
`isoexec/pinned-wheels/wheels.txt`. GitHub release filenames replace `+` with `.`;
the script restores the wheel's original filename locally. Upstream download
failures fall back to the public release mirror, with the same required digest.

Torch, Triton, CUTLASS DSL, FlashInfer, CUDA libraries, Transformers, tokenizer,
and Ray versions are constrained on every dependency solve. Ray 2.51.1 matches
this machine's externally managed cluster. SGLang installs from the recorded
commit with optional Rust extensions disabled; its native GDN dependency profile
is intentionally replaced by the IsoExec numerical profile. TransferQueue uses
the commit recorded in verl's lock file. Grammar generation and native SGLang
models are not certified by these IsoExec import probes.

`env.sh` places Python bytecode, CUDA, Inductor, Triton, FlashInfer, PyTorch,
Hugging Face, extension builds, and temporary files under the selected root. It
also selects the pinned CUDA/cuDNN libraries before inherited system libraries.
Source it in the driver and forward its settings to fresh workers. Each job must
reserve its own GPUs; the builder does not allocate them.

The script checks real imports of FA3, vLLM, Megatron, and requested framework
entrypoints. It also compiles a CUDA source against FlashInfer's bundled CCCL
headers: mixing nvcc 13.2 with CUDA 13.0 runtime headers passes Python imports
but fails the first sampling JIT. The compiler/CRT/NVVM are coherently pinned to
13.0.88 and the runtime headers to 13.0.96. `environment-receipt.json` records wheel digests, source commits,
working-tree hashes, and CUDA availability. `requirements-resolved.txt` records
the installed environment. `pip-check.txt` retains package metadata conflicts:
the certified nightly profile intentionally overrides upstream runtime pins.
Successful imports establish installation, not numerical or end-to-end training
certification. Run the model and framework gates separately.

To verify the builder independently of an existing environment:

```sh
python IsoExec/tools/bootstrap_env.py \
  --root /mnt/local_store/isoexec-build-clean \
  --sglang-source /home/ray/default/sglang \
  --verl-source /home/ray/default/verl
```

The first fresh-root validation passed on 2026-09-09 with all five wheel hashes
and real vLLM/Megatron/verl PPO/SGLang engine imports. Later framework import
failures found during actual launches are added to the bootstrap and retested.

## SkyRL receiver validation

The reconstructed `SkyRL-IsoExec-Standalone` worktree restores the standalone
Megatron/vLLM hooks on SkyRL base `0b286bac`. Other SkyRL training/rollout backend
combinations still refuse explicitly. The wrapper keeps native microbatch and
optimizer scheduling; IsoExec supplies the model, scoring, gradient finalizer,
verified logical weight stream, and mandatory independent pre-update comparison.

```sh
source /mnt/local_store/isoexec-build-clean/env.sh
"$PY" IsoExec/tools/validation/run_skyrl_receiver.py \
  --checkpoint /mnt/local_store/isoexec-bringup/models/Qwen3.5-9B \
  --env /mnt/local_store/isoexec-build-clean/env.sh \
  --out /mnt/local_store/isoexec-bringup/skyrl-receiver-9b
```

The launcher reserves a real GPU through the existing Ray cluster and releases
its own actor on exit. This gate compares the native SkyRL Megatron wrapper's
scores with vLLM prefill/captured decode, negates and restores the LM head,
streams every logical weight through native CUDA IPC, and checks destination
bytes after level-2 sleep/wake. It does not perform an optimizer step. The NCCL
variant (`--transport nccl`) reserves two GPUs and separates the engine/trainer.

On 2026-09-09 the real 9B IPC receiver gate passed both cycles with 499 applied
tensors, exact post-wake destination bytes, and maximum log-probability
difference 0. Receipt: `/mnt/local_store/isoexec-bringup/skyrl-receiver-9b-r2/gate.json`.
The separate native optimizer gate (`--gate train`, tiny checkpoint) passed two
accumulated microbatches with deferred gradient synchronization, a distributed
optimizer step, and changed LM-head weights and scores (gradient norm
41.7301025390625). Receipt:
`/mnt/local_store/isoexec-bringup/skyrl-train-tiny-r2/gate.json`.
These two gates establish receiver/scoring and optimizer behavior separately;
they do not constitute a complete native PPO loop.

Runtime CPU coverage passed 441 tests with 2 skips; follow-up SkyRL configuration
and native IPC callback tests also pass. The callback test exercises the original
IPC decoder with IsoExec's metadata header. Without the restored callback the
native decoder incorrectly treats `__isoexec__/handshake` as a model parameter.

Native SkyRL jobs must explicitly select the externally managed Ray address,
e.g. `RAY_ADDRESS=10.1.47.241:6379` on this machine. Changing `TMPDIR` changes Ray's
local address discovery. The IsoExec-enabled entrypoint now defaults to
`address="auto"` (join only), so it cannot silently create a second local cluster.

To exercise a complete one-step native PPO launch with a tiny fixture:

```sh
source /mnt/local_store/isoexec-build-clean/env.sh
python IsoExec/tools/validation/run_skyrl_ppo_tiny.py \
  --checkpoint /mnt/local_store/isoexec-bringup/models/tiny-qwen35-attn \
  --out /mnt/local_store/isoexec-bringup/skyrl-ppo-tiny \
  --ray-address 10.1.47.241:6379
```

This creates a task-local tokenizer copy and two synthetic GSM8K-format prompts,
then runs the native `BasePPOExp` entrypoint. It requests one GPU through the
framework's placement group. Synthetic rule rewards may be zero; use the separate
optimizer gate above to establish a nonzero training update.

The native tiny PPO loop passed on 2026-09-09: `BasePPOExp` completed one global
step with four eight-token rollouts, independent trainer scoring, policy
backward/optimizer scheduling, and post-step weight synchronization. All
minibatch rollout-logprob absolute differences were exactly zero; policy KL was
zero. Synthetic rewards and gradients were zero as anticipated. The process
exited 0 after `Training done!`. Receipt:
`/mnt/local_store/isoexec-bringup/skyrl-ppo-tiny/gate.json`; detailed log:
`/mnt/local_store/isoexec-bringup/logs/skyrl-ppo-tiny-r2.log`.
That historical run logged unclosed aiohttp sessions during teardown; it still
exited cleanly. The subsequent owning-loop cleanup correction and client tests
are recorded in the [35B validation report](../../docs/validation/2026-09-10-dapo35.md).

Add `--synthetic-reward` to use a deterministic continuous response-checksum
reward and require a nonzero gradient plus changed LM-head weights in the native
HF export. This variant also passed: gradient norm 10.55845832824707, 47 changed
weight tensors including the LM head, exact rollout/trainer logprobs, completed
post-update weight synchronization, and exit 0. Receipt:
`/mnt/local_store/isoexec-bringup/skyrl-ppo-checksum/gate.json`. The launcher now
records its own log and checks these conditions before writing a PASS receipt.

For the Qwen production topology, add `--production-topology --cudagraph` to
`run_skyrl_ppo_tiny.py --synthetic-reward`. This uses eight GPUs, trainer
TP4/EP8/DP2, inference TP8, and `FULL_DECODE_ONLY` graph replay. The fixture must
support those partitions (the `tiny-moe` fixture does). This remains a short
integration check; it does not measure full-model production throughput.

When verl is selected, the builder applies the audited, idempotent TransferQueue
namespace patch and writes `transfer-queue-patch.json`. Native concurrent jobs
must set distinct Ray namespaces and `TRANSFER_QUEUE_RAY_NAMESPACE` values so
one job's shutdown cannot remove another job's controller.

## Production DAPO comparison

`run_dapo_production.py` accepts an exported W&B baseline configuration, a local
checkpoint and a prepared dataset directory. It validates the migrated native
SkyRL configuration before launching, and records configuration changes, dataset
hashes, logs and exit status under a fresh `/mnt/local_store` output directory.
Use `--prepare-only` to inspect the configuration without reserving GPUs.
`--steps 5` means five global iterations, or twenty optimizer mini-batches for
the recorded 128-prompt/32-prompt-mini-batch recipe.
Native SkyRL also evaluates on the final step when `eval_interval` is positive,
even if that interval exceeds five. Evaluation time is reported separately.

Prepare DAPO/AIME data with the corrected native SkyRL
`examples/train/algorithms/dapo/data_preprocess_dapo_aime.py --data-dir ...`.
It preserves first-occurrence order during deduplication. Keep the raw source
revision and cleaned-file hashes with the experiment: a shuffle seed alone does
not reproduce batches when input row order changes. Do not regenerate an active
run's datasets.

`compare_dapo_runs.py --root ... --run-dir ... --watch` writes the W&B history,
matched-step metric report and optional Matplotlib plot. Its PASS status covers
successful completion, finite nonzero gradients and exact pre-update scores;
historical throughput and reward parity require separate assessment. See the
[35B validation report](../../docs/validation/2026-09-10-dapo35.md) for baseline
identifiers, the full workload and comparison limitations.
