# Native controlled-gradient optimizer test

**Result: 128/128 updates passed, with zero cross-rank disagreements.** The negative control correctly identified a rank-6 CPU-gradient bit flip at `cpu_before.grad`. All test processes exited successfully and all eight GPUs were released (`nvidia-smi` reported no compute processes).

This was a standalone diagnostic under `step13-investigation`, with no repository/runtime edits, Ray lifecycle operations, model-forward/backward execution, or production restart.

| Check | Observed |
|---|---|
| Native topology | TP4, DP2, EP8, ETP1; exact production TP/DP group membership |
| Router geometry | 40 × FP32 `[256,2048]`, one 80-MiB DDP bucket |
| Layer-1 placement | Offset 19,922,944 floats; entirely owned by ranks 4/5/6/7 |
| Native optimizer | Dense and expert `HybridDeviceOptimizer`, precision-aware CPU AdamW, 100% CPU offload, overlap enabled |
| Controlled updates | 128; all 40 final routers equal across all 8 ranks every update |
| Nontrivial updates | Focal router changed on 127 updates; initial LR warmup update was 0 |
| Clipping | 64 clipped and 64 unclipped updates; controlled norms approximately 68.12 and0.03326 |
| Offload/reload | 32 complete cycles using actual SkyRL helpers |
| Focal state coverage | Post-DP/post-clip gradients, CPU gradient/parameter/moments/counter before+after Adam, post-H2D/native gather/completion repair/reload |
| Long-run update time | 29.77 seconds, excluding process startup |
| Negative control | Owner 6 gradient bit flip at update 2, caught at first altered boundary |
| Control dump | All 8 rank tensor dumps retained externally, total 761MiB |

Actual buffer receipts confirm the ownership calculation from the production failure: ranks 0–3 do not own layer 1 router optimizer state; ranks 4–7 each own a complete TP replica. Both native optimizer instances are real Megatron/HybridDeviceOptimizer instances; the harness does not emulate reduction, clipping, Adam, copy-back, or parameter gathering.

Evidence:

- [Long result](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-128-v1/result.json), [long log](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-128-v1.log), [rank6 per-update hashes](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-128-v1/rank6/updates.jsonl), [rank6 native setup](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-128-v1/rank6/setup.json).
- [Negative-control result](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-control-v1/result.json), [control log](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-control-v1.log), [rank6 snapshots](</mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-control-v1/rank6/failure-update 2.pt>).
- [Source/config SHA256 manifest](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-probe-summary.json), [harness](/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer_pipeline_probe.py), [launcher](/mnt/local_store/refusal-work-20260919/step13-investigation/run-optimizer-probe.sh), [method and limitations](optimizer-probe-README.md).

The bit flip was small enough that the CPU parameter and moments remained equal after that update. The diagnostic still caught the unequal CPU gradient. This verifies that a clean parameter hash alone is weaker than a complete intermediate-state comparison; it does not show that production had this same kind of fault.

The result narrows the investigation: identical-within-TP controlled gradients survived native DP averaging, clipping, CPU Adam updates, copy-back, gathering and offload/reload without replica divergence. It supplies no evidence for a general deterministic defect in that tested update pipeline.

It does **not** rule out a production-only gradient producer error, different GEMM/dispatch context, preexisting unequal Adam state, full-model memory-pressure effects, or a race masked by the diagnostic copies. Intermediate snapshots focus on layer 1; all 40 routers are checked at the final boundary. BF16 dense/expert carrier buffers are much smaller than production; although their real native optimizer paths execute, this is not a complete 35B memory-layout test. Boundary copies synchronize the current CUDA stream. The source audit's next useful measurement remains the first production router-gradient/state disagreement, before any attempted corrective broadcast.

The initial smoke-v1 stopped before updates because the external parameter carrier omitted the `pg_collection` attribute required by the real IsoExec finalizer constructor. Adding the actual native process-group collection to that carrier resolved startup; smoke-v2, long-run and control then passed. No production code was changed for this repair.
