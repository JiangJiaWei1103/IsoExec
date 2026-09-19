# Future verl / slime integration: source audit, not implementation

Audited 2026-09-19. This is a read-only integration-boundary assessment requested alongside the
SkyRL F2-F4 refactor. It does not enable either framework or qualify any GPU topology there.

## Conclusion

Most numerical, model, topology, scoring, and weight-verification implementation can remain in
IsoExec. Small framework-owned call sites are plausible, but **small framework patches do not
mean a small total integration project**. Full-row production/transport, distributed refusal,
weight ownership, and lifecycle qualification remain necessary. Installing the package alone
does not establish this SkyRL full-distribution workflow on either current upstream framework.

- **verl is closer:** IsoExec already contains a framework adapter, and current upstream has
  engine/checkpoint extension mechanisms. The existing adapter compares sampled-token scores,
  refuses PP/CP and per-replica inference DP, and has not inherited SkyRL's new GPU qualifications.
- **slime has useful hooks, but is not a drop-in vLLM target:** the inspected rollout lifecycle
  creates SGLang engines. A custom rollout generation function does not replace that lifecycle.
  Its before-logprob/train hooks do not receive the training batch needed for full-row comparison.

## Pinned primary sources

- verl: `3efe38c759c14622fd1b2c9e3679f2d02f86bdac` (upstream main snapshot).
- slime: `5bae5bb7928d65906e24e99f5b5d3f99a4daaf93` (upstream main snapshot).
- IsoExec adapter inspected at `799ce79b351460557aa5079ab085be1c0b33e321`; no verl/slime code
  changed in the F2-F4 refactor. Source archives and head metadata are preserved in the excluded
  campaign evidence directory. These are source-derived conclusions, not runtime measurements.

## verl: existing seams and remaining work

| Native owner / call site | What exists | Package-owned implementation / remaining seam |
| --- | --- | --- |
| `TrainingWorker.__init__` -> `EngineRegistry.new` | Engine selection by model type, backend, device/vendor | Reuse the IsoExec Megatron engine adapter; add an explicit opt-in class/factory selection seam if no suitable extension is provided. Do not overwrite private registry state or impersonate a hardware vendor. |
| `HFModelConfig.__post_init__` | Imports `external_lib` | Useful for loading integration code, but module import alone does not replace an already registered Megatron engine. Check initialization in every worker, not just the driver. |
| Actor initialization -> checkpoint engine registry | `custom_backend_module` imported before backend selection | A package checkpoint/weight-transfer adapter can use this real extension point, preserving sender/receiver agreement and bounded memory. It does not automatically provide per-destination metadata or version acknowledgement. |
| vLLM server -> `TokenOutput` | Current producer extracts each sampled token's logprob; `extra_fields` exists | Package codec can be reused, but full-vocabulary rows must actually be produced, retained through the agent loop/batch, masked and consumed before optimization. A field's existence is not end-to-end wiring. |
| Policy inference -> optimizer | Native actor owns scheduling and update order | Small native call sites select package scoring/verification; reference scoring must stay outside the policy-vs-rollout equality gate. Distributed failure must prevent all relevant optimizer calls. |

The engine registry rejects duplicate keys. `get_rollout_class` currently uses a fixed mapping of
backend/mode to class paths; no public registration function was found in that inspected module.
Thus `external_lib` is not evidence for a zero-patch rollout replacement.

Primary call paths:
[engine creation](https://github.com/verl-project/verl/blob/3efe38c759c14622fd1b2c9e3679f2d02f86bdac/verl/workers/engine_workers.py#L136),
[registry semantics](https://github.com/verl-project/verl/blob/3efe38c759c14622fd1b2c9e3679f2d02f86bdac/verl/workers/engine/base.py#L339),
[external module import](https://github.com/verl-project/verl/blob/3efe38c759c14622fd1b2c9e3679f2d02f86bdac/verl/workers/config/model.py#L148),
[checkpoint plugin](https://github.com/verl-project/verl/blob/3efe38c759c14622fd1b2c9e3679f2d02f86bdac/verl/workers/engine_workers.py#L679),
[sampled-token producer](https://github.com/verl-project/verl/blob/3efe38c759c14622fd1b2c9e3679f2d02f86bdac/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L710),
[rollout class mapping](https://github.com/verl-project/verl/blob/3efe38c759c14622fd1b2c9e3679f2d02f86bdac/verl/workers/rollout/base.py#L88).

Existing package limits are explicit in `isoexec/integrations/verl/`:

- `training.check_scores` compares `rollout_log_probs` and `old_log_probs` under `response_mask`
  using `torch.equal`. This is sampled-token equality, not full-vocabulary raw-bit equality.
- `megatron.IsoExecMegatronEngine` refuses PP>1, CP>1/dynamic CP, VPP, routing replay, QAT,
  non-bfloat16 and unsupported checkpoint/FSDP modes. These refusals must not be removed just
  because a different SkyRL adapter has passed PP/CP cases.
- `rollout.configure` currently requires DP1 per rollout replica and full named-tensor updates.
- Existing `forward_step`, optimizer-finalization and logical weight export can be adapted;
  the core numerical implementation need not be copied into verl.

## slime: useful hooks and missing contracts

| Native owner / hook | Verified behavior | Consequence |
| --- | --- | --- |
| `_get_model_provider_func` / `custom_model_provider_path` | Calls custom provider with pre/post-process flags and optional `vp_stage` | IsoExec can provide the model adapter. It must satisfy Megatron scheduling, packed inputs, gradient finalization and model attributes used by slime. |
| `custom_megatron_init_path` | Runs after distributed/seed/tokenizer/microbatch initialization | Useful setup seam; not permission to rebuild different process groups or mutate a live optimizer. |
| `custom_megatron_before_log_prob_hook_path` | Receives `(args, model, store_prefix)` | Can distinguish reference/policy setup, but has no batch/full-row evidence argument. Cannot alone implement the required per-batch comparator. |
| `custom_megatron_before_train_step_hook_path` | Receives args, rollout/step IDs, model, optimizer and scheduler after gradient zeroing | Again no training batch. A small explicit batch-aware comparison seam is needed if the producer/consumer contract cannot be supplied through an existing path. |
| `custom_convert_samples_to_train_data_path` | Customizes rollout-to-training data conversion | Can carry full-row evidence, but downstream packing, CP/TP ownership and scorer consumption still require proof. |
| `create_weight_updater` | Selects built-in disk/delta/IPC/NCCL updater classes | A package updater/export selection seam is preferable to copying IsoExec weight semantics into slime. Current native conversion assumes Megatron parameter naming/layout. |

The post-write hook is for **disk publication**, not a replacement for the NCCL/IPC tensor exporter.
`named_params_and_buffers` rewrites native decoder/expert names and offsets; wrapping an IsoExec
model through `custom_model_provider_path` does not establish correct weight export through it.
With `offload_train`, the current actor can destroy/recreate process groups across sleep/wake.
Any IsoExec-held group references must remain valid or be explicitly rebound; import/config hooks
alone do not establish this lifecycle contract. The source exposes an opt-out for default WORLD
destruction, not a blanket proof that every cached subgroup remains usable.
[Offload group lifecycle](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/actor.py#L75).

The current `RolloutManager` calls `start_rollout_servers`, which resolves SGLang configuration;
`engine_group` constructs `ray.remote(SGLangEngine)`. External rollout setup also wraps
`SGLangEngine`. Therefore the current vLLM-only PR cannot be described as a drop-in slime
integration. Future choices are a separately qualified SGLang adapter, or a separately designed
vLLM lifecycle integration. Neither is implemented or approved by this audit.

Primary call paths:
[model provider](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/model_provider.py#L92),
[initialization hook](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/initialize.py#L100),
[logprob hook](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/model.py#L454),
[training hook](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/model.py#L557),
[updater selection](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/update_weight/__init__.py#L10),
[native parameter export](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/megatron_utils/update_weight/common.py#L128),
[rollout initialization](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/ray/rollout.py#L45),
[SGLang engine owner](https://github.com/THUDM/slime/blob/5bae5bb7928d65906e24e99f5b5d3f99a4daaf93/slime/backends/sglang_utils/engine_group.py#L103).

## Boundary to preserve now

- Shared core: model/kernel semantics, topology admission, full-row raw-bit comparison, logical
  weight identities and destination layout, version acknowledgement and refusal.
- Shared integration utilities: full-row codec (`isoexec.integrations.full_distribution`), not
  SkyRL-specific batch types or process ownership.
- Per-framework IsoExec adapter: configuration translation, model/scoring hooks, batch alignment,
  weight export/receiver glue, and framework-specific RPC names.
- Framework: actual actor/scheduler/resource ownership, native call timing and small explicit
  data/API seams. Do not use broad global monkeypatches merely to report zero framework edits.

No numerical kernels or shared core modules acquired SkyRL imports in F2-F4. Its new SkyRL
helpers remain under `isoexec.integrations.skyrl`; moving a helper there does not make it a
framework-neutral implementation by itself.

## Future acceptance, not an authorized test launch

Before estimating framework patch size, prototype the real engine-selection, full-row
producer-to-consumer and weight-sync seams against pinned upstream revisions. Start with CPU
contract tests, then the smallest memory-feasible H100 serial case with two optimizer steps,
three acknowledged weight versions, full-row bit equality and a one-bit pre-optimizer refusal.
Add only the parallelism/lifecycle envelopes the new adapter actually claims. Preserve manifests,
arrays, hashes and independent verification; do not transfer SkyRL PASS labels to another framework.

Unknowns: actual current-upstream runtime compatibility, full-row payload overhead, integration
patch size, and all future framework GPU results. No claim of zero-code installation or complete
parallelism support is made.
