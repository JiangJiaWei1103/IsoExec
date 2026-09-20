# 50-step production acceptance: PASS

Run `isoexec-state-dapo35-20260920T004331Z`,
[W&B 3nq351iz](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/3nq351iz),
finished on 2026-09-20 with exit code **0**. W&B reports **finished**, with exactly
50 training rows, and Ray reports **0/8 GPUs used**, no resource demands and no
GPU compute processes. No new production run was launched.

## Acceptance checks

| Check | Result |
| --- | --- |
| Completed training steps | 50/50 |
| Pre-update rollout/trainer logprob difference | min/max/mean/std exactly 0 on every step |
| Clean optimizer updates | 200/200 |
| Engine weight receipts | 50 steps × 8 ranks at both post-sync and pre-sleep |
| Trainer sync/scoring/provenance | Complete for all 50 steps × 8 ranks |
| Optimizer phase receipts | 200 updates × 8 ranks × 3 phases = 4,800 |
| Advancement ledger | 1,600 rank-updates; 168,800 selected owned-parameter rows advanced |
| Gradient norms | All 50 finite; range 0.1233413517–0.2735995110; final 0.1426374689 |
| Refusals / update violations / archive gaps | None |
| Launch source verification | All 763 IsoExec + 683 SkyRL recorded files unchanged |
| Private loaded extensions | 144 mappings across 16 GPU processes; 9 unique files; no replaced/deleted mapping |
| Final HF export | 85 shards, 1,478 tensors, 71,053,502,208 tensor bytes; complete index/header/offset/size checks |
| Terminal state | Process exit 0, W&B finished, GPU resources released |

These are the pre-update contract differences. Nonzero minibatch differences after
optimizer updates are expected and were not substituted for the contract check.
The final evaluation's source synchronization ordinal 51 is retained separately;
it is not an additional training step.

The authorized configuration was retained: trainer TP4/EP8/ETP1/PP1, rollout
TP8, batch128 × 16 samples, 20,480-token microbatch packing, and rollout-router
replay **off**. Resumable checkpoints were disabled (`ckpt_interval=-1`). The
positive HF export interval also enables a final export; final evaluation and
that export completed normally after the 200th update. Final evaluation logged
an average score of 0.3770833 and pass@32 of 0.9333333.

## Source and shutdown

The run used live IsoExec `509df081d264da8dd06b8caa83451757408e2666` and SkyRL
`b92829e9b36ccf59a988d8b4a13e2d970da49d70` plus its launch-recorded working changes.
The cleanup implementation `91aa430` was isolated in a sibling worktree and was
**not** used by this production run. Subsequent cleanup GPU validation is recorded
separately in `2026-09-20-cleanup.md`.

The driver exited naturally at the configured 50-step limit. All live processes
recorded as belonging to this run retired and released their GPUs. Eight exited
engine workers remained as resource-free zombies awaiting PID1 reaping; no
signal was sent to PID1 or any cluster process. Ray stayed running. The owned
passive journal observer was stopped after its complete terminal snapshot was
retained; the other observers exited themselves.

The final model is at:
`/mnt/local_store/isoexec-sm90-prod/isoexec-state-dapo35-20260920T004331Z/exports/global_step_50/policy`.
It is an HF model export, not a resumable optimizer checkpoint.

## Interpretation and evidence limits

This meets the prolonged 50-step acceptance target and supports the effectiveness
of the current fixes, including deterministic norm backward accumulation. It does
not isolate the historical mismatch's causal chain: more than one fix preceded
this run, and a clean run cannot prove that all possible rare failures are gone.

The archive contains 8,100 referenced objects totaling 73,873,613,104 bytes. This
final audit verified every object's presence, recorded size and canonical key;
it did not rehash all 73.9 GB. The retained diagnostic projections exclude clean
historical traces, request outputs and transient gradient-hash payloads. Full
KV/GDN/conv device state, private pool ownership maps, scheduler free-list order
and complete graph-node/workspace bindings are not covered. Fingerprints are
not cryptographic proofs of tensor-byte equality, and the optimizer ledger covers
selected TP-replicated parameters. Export validation checked structure without
loading all tensor values or checking their finiteness.

Machine-readable results, per-step W&B metrics, immutable observer snapshots and
their SHA256 receipts, source checks, mapped-extension checks, export checks and
GPU/process retirement evidence are retained under:
`/mnt/local_store/refusal-work-20260919/final-50step-audit/`.
Start with `FINAL.json`, `wandb-metrics-audit.json`,
`terminal-evidence-receipt.json`, and `REPORT.md`.
