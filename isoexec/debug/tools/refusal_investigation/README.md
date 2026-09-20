# Refusal investigation probes

The [investigation report](../../../../docs/validation/2026-09-19-refusal/README.md)
records results, limitations and external artifact locations. These are bounded
diagnostics for the observed production configuration; a clean probe does not
establish that the historical mismatch is fixed.

Shell launchers require a source checkout with the repository’s `tools/validation`; they are not installed-wheel entrypoints.

Source lives in this repository. Generated outputs, caches, environments and
weights remain under `/mnt/local_store`. The distributed probes use eight GPUs;
the source-dump control uses two. Check that the assigned GPUs are available
before running them.

| Entry | What it exercises |
| --- | --- |
| `full_model_backward_probe.py`, `run-full-model-backward.sh` | Actual 35B checkpoint, TP4/DP2/EP8 trainer, checkpoint recomputation, all router gradient/accumulation boundaries, native optimizer. |
| `moe_backward_probe.py`, `run-moe-backward-probe.sh` | One production-shape MoE layer, accumulated backward, checkpointing, injected gradient control. |
| `optimizer_pipeline_probe.py`, `run_optimizer_probe.sh` | Actual distributed optimizer with controlled gradients and exact FP32 router-buffer layout. |
| `cpu_adam_probe.py` | CPU fused AdamW thread/alignment and denormal-mode comparisons. |
| `router_dw_probe.py` | Native forward-scoped router weight-gradient GEMM across shapes/layouts. |
| `source_dump_gpu.py` | Two-rank injected source mismatch, collective refusal and exact replica dumps. |
| `run-production.sh`, `baseline-4jb7eaem.json` | Production configuration matching the reference run, capped at 50 steps, with private external build directories. |

The full-model and MoE launchers resolve the source repository from their own
location. `--source /path/to/snapshot` selects a preserved baseline. Give each
source variant a separate cache directory and each invocation a fresh output.

Launchers that use SkyRL accept `SKYRL_SOURCE`, defaulting to
`/home/ray/default/SkyRL`. Select the paired checkout explicitly when testing a
separate IsoExec tree; the launcher selects IsoExec from its own repository:

```bash
SKYRL_SOURCE=/path/to/paired/SkyRL \
  bash /path/to/IsoExec/isoexec/debug/tools/refusal_investigation/run-production.sh \
  paired-source-review --prepare-only
```

The same override applies to tiny, full-model, MoE, and optimizer probes.
Performance comparison tools already select both source trees in their manifests.

Example full-model diagnostic:

```bash
export FULL_PROBE_CACHE=/mnt/local_store/refusal-tests/live-cache
export FULL_PROBE_OUT=/mnt/local_store/refusal-tests/live-short
bash isoexec/debug/tools/refusal_investigation/run-full-model-backward.sh \
  --tokens 128 --microbatches 2 \
  --recorded-requests /mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/.client-1093948/step12/request-outputs.jsonl
```

Use `--cpu-snapshots` for long sequences when retaining all layer captures on GPU
would exceed memory. Capture copies and comparisons alter execution timing;
these tests cannot exclude a timing-sensitive fault.

The optimizer launcher accepts `OPTIMIZER_PROBE_OUT`,
`OPTIMIZER_PROBE_UPDATES`, `OPTIMIZER_PROBE_THREADS`, and an optional
`ISOEXEC_PROBE_SOURCE_ROOT`. The CPU Adam probe requires
`CUDA_VISIBLE_DEVICES=''` and an external `--out`; run each `--ftz` mode in a
fresh process. The router dW and source-dump probes accept an external `--out`
and run through `torch.distributed.run` with eight and two ranks respectively.
Set their `PYTHONPATH` to this repository and dependency caches to external paths.

To inspect the production configuration without starting a job:

```bash
bash isoexec/debug/tools/refusal_investigation/run-production.sh \
  isoexec-refusal-config-review --prepare-only
```

Omitting `--prepare-only` starts production. The launcher reads the existing
external W&B secret file without copying credentials into the repository.
