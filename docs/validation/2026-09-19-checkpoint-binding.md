# Checkpoint wrapper bypass during trainer recomputation

The Megatron host imported `random.checkpoint` by value before
`install_trainer_kernels` installed the recompute wrapper. The installer replaced
the module attribute, but `IsoExecModel.run_layers` kept calling the original
function. Consequently, the wrapper's thread-local recompute marker was absent
during checkpoint re-forward.

The forward-only matmul dispatcher needs this marker inside custom autograd
`Function.forward`: that method runs with gradients disabled even during
recomputation, while the enclosing backward graph task is active. Without the
marker, the dispatcher can classify that forward as backward and choose native
cuBLAS instead of the batch-invariant forward provider.

The fix imports the module and resolves `random.checkpoint` at call time. It
does not change the checkpoint implementation or actual backward selection.

## Regression and validation

`isoexec/runtimes/megatron/tests/test_checkpoint_binding_cpu.py` reproduces the
host-before-installer import order in a fresh process. It exercises the actual
host span and recompute wrapper with a CPU reentrant checkpoint adapter and a
custom autograd function. Before the fix, only the recomputed forward selects
the backward scope. Afterward, both forwards select the forward scope, actual
backward remains outside it, gradients are exact, and the marker is restored.
The regression and existing host CPU tests passed: 52 tests.

An eight-GPU probe using the failed production snapshot independently confirmed
the stale alias. Six checkpointed production-shape MoE cases remained bitwise
equal across tensor-parallel ranks. Detailed telemetry also found identical
original/recomputed MoE outputs and no native forward MM/BMM calls. These tests
confirm the wiring defect but do not establish a numerical effect in that MoE
subgraph.

## Relation to the production refusal

Run `avoueh70` refused before sync version 13 after optimizer batch 12: trainer
replicas of `lm.layers.1.mlp.router.weight` differed between ranks 2/6 and the
other six ranks. Rank 6 owns the optimizer update for that DP pair. The source
check ran before transport or engine generation. Saved hashes establish the
different bytes but cannot establish their numerical magnitude.

The checkpoint fix is not yet proven to explain this refusal or the earlier
sparse rollout logprob mismatches. Isolated router backward, full MoE backward,
and controlled-gradient optimizer probes passed; full-model backward and a new
50-step production run remain necessary validation. Source-conflict tensor
capture was fixed separately in commit `d1cbd8c` so a subsequent refusal retains
the actual conflicting replicas.

Detailed evidence is retained under
`/mnt/local_store/refusal-work-20260919/`, including
`checkpoint-late-binding-audit.md`, `checkpoint-import-order.json`, and
`step13-investigation/moe-backward-report.md`. The failed production snapshot
and the live IsoExec source were preserved.
