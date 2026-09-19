# Actual MoE backward probe — 2026-09-19

**Result:** no unplanted replica difference reproduced. The full production-shape MoE backward, including its native EP transport and TP restoration, was bitwise equal within each TP group for all tested cases. A one-bit control in rank2 dlogits was correctly localized and its actual downstream dW/dx differences were preserved. GPUs were released after every coordinated run; final nvidia-smi was empty. The failed production snapshot was not edited.

## What ran

External [harness](/mnt/local_storage/refusal-work-20260919/step13-investigation/moe_backward_probe.py), [launcher](/mnt/local_storage/refusal-work-20260919/step13-investigation/run-moe-backward-probe.sh), and [machine-readable summary](/mnt/local_storage/refusal-work-20260919/step13-investigation/moe-backward-summary.json). The launcher uses the installed production environment and frozen source snapshot, with independent copied/extended build caches under `step13-investigation/moe-backward-cache`. No source cleanup was applied to live trees.

The harness builds the actual production ModelConfig and Stack on meta, then calls the production `shard_meta` with native MCore TP4/DP2/EP8/ETP1 groups and the production per-communicator channel policy. Only the resulting existing `lm.layers.1.mlp` is materialized. Thus router[256,2048] FP32,32 held experts per rank, shared-expert sharding, route ordering, native dispatch/gather/scatter and bindings all come from the real implementation. Its expert storage uses the differentiable stack path, matching `release_to_storage_owner` before native Megatron DDP.

Weights are deterministic synthetic values at the exact logical/local shapes; shared slices are taken with the actual LocalSpec. Inputs/upstream gradients are identical within each TP group and different between DP groups. The module is called with `aux={}`, preserving the production training branch that computes scores_full despite no aux loss. The first smoke alone used aux=None; it is not counted as the aux={} matrix.

Hooks only clone device tensors during forward/backward. After the entire backward completes, TP peers compare exact bit patterns in x, logits, routing indices, probabilities, output, full returned dprobs, dlogits, local dW, accumulated dW, and dx. The dprobs hook is on the original routing probability tensor and sees the native `_TPShardTokens.backward` all-reduce result; no substitute gradient transport is installed. All comparisons retain nonfinite counts. Native scoped mm/BMM exceptions are recorded, preserving the production fallback semantics while exposing any occurrence. No runtime native exception occurred.

## Results

- Smoke:1 microbatch/rank, all10 boundaries clean (aux=None, setup validation only).
- Main training-branch matrix:28 microbatches/rank, four accumulated microbatches at base token counts17,127,511,1024,2048,4096,8192. Microbatch counts vary by0/3/6 tokens; DP-rank1 adds11. All8 ranks and all10 boundaries clean. Elapsed measured loop~73seconds; peak allocated~2.36GB/rank.
- Native host checkpoint mode:6 microbatches/rank at17,511,8192, two per accumulation. All TP boundaries clean; original/recomputed router logits equal. Each case performed two forwards and two native mm backward calls. Measured loop~26seconds.
- Checkpoint telemetry:one511-token case/rank additionally compared the whole initial/recomputed MoE output and recorded native mm/BMM calls occurring inside forward. Whole outputs and logits were exactly equal; no native mm/BMM call occurred inside either forward. Two native mm backward calls/rank, zero native BMM wrapper calls. Loop~8seconds.

The full module uses indexed expert kernels whose backward does not necessarily traverse the observed generic native-BMM wrapper. Zero wrapper calls does not mean no expert backward ran: full dprobs, local dW, and dx were present and finite, and the combine implementation logged backward_served.

## Checkpoint alias finding and scope

`isoexec/runtimes/megatron/host.py:51` imports checkpoint by value before `install_trainer_kernels` in the actual `build_module` import order. The scope installer later patches the defining random module and tensor_parallel module attributes. The actual host alias differs from the patched module on all8 probe ranks. The recompute test deliberately calls `megatron_host.mcore_checkpoint`, not the later-patched module attribute, so it includes this stale-reference condition.

This is a real stale-reference condition, but this MoE experiment demonstrates no resulting forward-provider change or numerical output difference. Router recompute carries grad-enabled autograd and the expert/shared implementations reach their explicit invariant providers. Do not call the alias the historical router-divergence cause based on this result. Other model regions are outside this one-module probe.

## Positive fault control

A separate run flips one mantissa bit of the largest-magnitude dlogits element on rank2. The first observed mismatch is exactly dlogits[386,59], one element (absolute delta0.00048828125). Upstream x/logits/indices/probs/output/full dprobs remain equal. Router local dW and accumulated dW differ in2048 elements (row59, max absolute delta0.00144195556640625); dx differs in1940 BF16 elements. All other ranks match their TP reference.

Every rank wrote `moe-backward-negative/rank<R>/first-mismatch.pt` (~225MB each), containing actual module parameters, upstream dy, and boundary tensors, so the differing rank can be compared against an exact clean reference. This control is deliberately injected; its pattern is not asserted to be the historical step13 pattern. No optimizer ran here, so the later DP all-gather pair2/6 is not part of this control.

## Remaining causal gap

This isolates the actual MoE subgraph, not a full transformer training step. It does not include GDN/attention/residual backward feeding this module, native DDP bucket accumulation, optimizer state, or the historical input/gradient values. The separate controlled-gradient optimizer probe covers the downstream native DDP/CPU AdamW path. Neither a clean isolated backward nor a clean controlled optimizer establishes that their real production junction was equal.

The next decisive boundary capture would use a real full-model teacher-forced backward with hooks around replicated router inputs, full dprobs/dlogits/local dW and the optimizer owner's reduced gradient/moments. Stop and save the first disagreement. Broadcasting or rounding replicated router weights would conceal the divergence rather than identify its origin. No production restart or numerical fix was made by this subtask.
