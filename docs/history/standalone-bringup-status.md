# Historical standalone bringup status

Archived during the 2026-09-10 documentation cleanup. This preserves the earlier bringup record, including superseded matrix results and previous-machine hardware issues. For current qualification, see [current status](../../STATUS.md); for the subsequent fresh-machine checks, see the [2026-09-09 validation report](../validation/2026-09-09-bringup.md).

Updated 2026-09-08 23:10 UTC. Controlled training is validated for the configurations below; general production readiness is not yet established. Carried reds remain. No commits or pushes have been made.

## Source and branches

| Tree | Branch / base |
| --- | --- |
| `/home/ray/default/IsoExec` | `unimodel-v4-standalone`, new repository with no commits |
| `/mnt/local_storage/isoexec-bringup/skyrl-worktree` | `unimodel-v4-isoexec`, SkyRL `0b286bac` |
| `/home/ray/default/verl` | `unimodel-v4-isoexec`, verl `84e014b4` |

The source SkyRL-IsoExec tree remains at `6ae8530`. The unrelated changes in
`/home/ray/default/SkyRL` have not been touched. Generated artifacts are under
`/mnt/local_storage/isoexec-bringup`; workspace usage is approximately 5.1 GiB.

## Implemented

- Independent `isoexec` package, lazy public imports, host registration, and
  bundled kernel sources and pinned-runtime manifest.
- Runtime-free trainer installation using owned copies of the pinned reduction
  kernels and integer convolution metadata. Provenance tests retain upstream
  symbol hashes.
- Explicit full-logical and local-shard weight loading, complete-stream coverage,
  applied-byte verification, and a shared receiver used by framework adapters.
- SkyRL Megatron/vLLM and verl classic FSDP/FSDP2/Megatron/vLLM/SGLang integration hooks, with
  one enable flag and a mandatory pre-update equality check.

## Validation results

| Check | Result / artifact |
| --- | --- |
| Package import with framework/runtime imports blocked | PASS; no CUDA initialization |
| Runtime-free tiny M2 oracle and backward | PASS, 105 entries match frozen M0; `gates/owned-runtime-free-m2-r2` |
| Runtime-free 9B M2 | PASS, 665 entries match frozen M0; `gates/owned-runtime-free-m2-9b` |
| SGLang tiny TP8 graphs, streaming weights, changed policy, sleep | PASS; `sglang/tiny-tp8-stream/gate.json` |
| SGLang alternating engine/reference schedule | PASS; `sglang/tiny-alternating-r3/gate.json` |
| SGLang 35B TP8 complete certificate | PASS, 1021.6 s; `sglang/35b-tp8-stream-final/gate.json` |
| SGLang / shared receiver CPU tests | 189 passed, 14 optional skips; 34 receipt-counter tests passed |
| Native SkyRL PPO loop | PASS, completed step one, exact pre-update/minibatch scores; `skyrl/driver-smoke/gate.json` |
| Native verl V1 PPO loop | PASS, completed step one, 32 exact response-token scores, nonzero gradient norm 9.77495575; `verl/ppo/native-r6.json` |
| Real SkyRL packed forward, backward, deferred gradient sync, optimizer | PASS; `skyrl/train-smoke.log` |
| Real verl FSDP2 step, export, in-place DCP restore | PASS; `verl/fsdp2-checkpoint-r6.json` |
| Core full pytest, including tiny M2/M6 GPU gates | 1,858 passed, 19 skipped, 1 carried failure in 364.83 s; `pytest-core-r4.log` |
| Owned metadata / package boundary follow-up | 67 passed; `pytest-owned-metadata.log` |
| Workspace configuration / package boundary follow-up | 14 passed; `pytest-owned-workspaces.log` |

The full suite has one existing FC2 two-leaf register-spill regression: 255
registers, four spill stores and four spill loads. It remains red. Relocation,
workspace-digest and invocation defects from earlier runs are fixed and retested.
Integration tests run separately against the actual framework branches.

Additional completed checks:

- SkyRL native forward/backward, deferred gradient reduction and distributed
  optimizer; checkpoint/optimizer restore and HF export.
- SkyRL vLLM IPC receiver: two changed/restored weight cycles, captured decode,
  sleep/wake, and exact trainer scores at policy temperature 0.7.
- Fresh verl FSDP2 and Megatron engines: model, optimizer and scheduler restore,
  followed by an exact next optimizer step. Attention-only fixtures isolate these
  checks from the carried GDN backward nondeterminism.
- Two-process vocabulary-sharded entropy and sum-of-squared-probability values
  and gradients match a full float64 reference; shared logits remain unchanged.
- Actual TP2/EP2 communicators retain the intended channel bounds without creating
  additional groups: TP 1–8, EP and expert-TP 1–16.

## Host and lifecycle certification

The initial 35B SGLang captured decode failure was a software lifetime defect:
symmetric pools grew after capture and freed allocations still referenced by the
CUDA graph. Captured pool generations now remain owned by registered buffers;
a two-GPU capture/grow/replay regression passes. The observed ECC counters did
not increase during the original failure.

The complete 35B SGLang TP8 certificate now passes: baseline and temperature-0.7
prefill/decode, batch invariance, actual captured decode, strict full weight sync,
changed-policy equality against a fresh TP1 trainer, and sleep/resync. Each update
carried 32,189 tensors / 71,053,494,528 source bytes in 1,038 buckets; each rank
verified 8,974,695,392 local copied bytes. The four streams took 205.416, 169.708,
166.141 and 165.713 seconds. These are full-broadcast gate costs, not production
local-shard throughput. The gate alternates engine/reference lifetimes to fit GPU
memory; it does not claim sleep releases graph-owned allocations.

Fresh FSDP2 and Megatron checkpoint/optimizer/scheduler restoration and exact next
steps pass. FSDP2 DP2 accumulation correctly defers replicated gradients with
native no_sync (8 averages become 4). Individual averages are exact; the two
backward schedules differ by at most 1.86e-9, so schedule equality is not claimed.
Bounded FSDP2 export passes tied/untied DP2 digest, residency and early-close/error
cleanup checks. Only one storage group is unsharded at a time.

The real verl vLLM IPC transfer passes native FSDP2 forward/backward/optimizer,
ten 1-MiB transfer buckets, exact temperature-0.7 trainer/generated scores, a
second sync and level-2 sleep/post-wake verification. Native classic FSDP DP2 to
SGLang TP2 HTTP/IPC transport also passes with exact
generated-token scores at temperature 0.7 on both trainer ranks. It copies
8,928,452 source bytes into a reusable registered 1-MiB buffer and uses twelve
int32 acknowledgments; `verl/sglang-transport-r6.rank0.json` and `.rank1.json`.

SkyRL's full NCCL transfer exposed asymmetric vLLM environment overrides. The
original torch and PyNccl communicators now receive channel bounds individually;
a live two-GPU probe verifies their retained settings and exact communication.
The native vLLM invariance hook now restores inherited protocol/network settings
and removes its process-wide algorithm/channel pins. The complete native SkyRL
NCCL engine transfer passes both changed/restored
weight cycles, 209 tensors, exact temperature-0.7 scores, and level-2 sleep/wake;
`skyrl/live-nccl-sleep2/gate.json`. No additional process groups were introduced.

Classic FSDP has a real storage host. DP1/DP2 tied/untied, recompute, optimizer,
bounded export and early-close/error cleanup pass. Fresh checkpoint restoration
reproduces scores, optimizer/scheduler state and the next AdamW step exactly on
the attention fixture. Native MoE no_sync reduces eight averages to four; every
average matches the independently gathered rank mean exactly. Final gradients
across the two backward schedules are not claimed bitwise equal. See
`fsdp/REPORT.md` for receipts. Both FSDP builders currently materialize the logical
model before DP sharding: these tests do not certify 35B FSDP initialization peak
memory or training throughput.

The full native SkyRL BasePPOExp loop passes HTTP rollout, independent pre-update
and minibatch score checks at temperature 0.7, backward/optimizer, completed step
one, and teardown; `skyrl/driver-smoke/gate.json`. Its default KV budget holds
41,008,599 tokens, with decode graphs and level-2 sleep. The fixture has zero rule
reward and therefore zero PPO gradient; the separate native training smoke proves
a nonzero optimizer update.

Native cache sizing now finalizes the GDN block map before permanent capture,
registers grown storage in the weights pool, and reserves a permanent padding
sentinel. CPU checks (42 passed) and actual eager/fused GPU capture, level-1
sleep/wake and replay pass; `skyrl/slot-map-gpu-r2.json`. Initialization performs
at most one copy of the initial mapping; forward execution never grows it.
The complete tiny TP2 vLLM engine gate also passes chunked prefill, decode padding,
capture and exact scores; `skyrl/vllm-tp2-final/gate.json`.

Megatron native idle model/optimizer offload passes: two optimizer steps have
identical gradient norms and full export digests with and without offload;
`verl/megatron-idle-offload-r2.json`. This is separate from the carried pinned
offloaded optimizer checkpoint limitations.

The wheel verifies all 502 source/resource files byte for byte, with
public imports tested outside the source tree and framework imports blocked;
`wheel-final.json`. This includes the native sampling-mask adapter and its tests.

The native HF-specific worker patch is replaced by canonical weight loading and
a registered sampling mask after raw scoring. The strengthened masked GPU transport
test passes: banning observed greedy token
13 changes generation to token 1932, exactly the masked trainer argmax. Raw scores
at temperature 0.7 remain exact before and after level-2 sleep/resync, including
fresh generation after wake; `verl/vllm-masked-transport-r2.json`. Six CPU tests
cover mask ownership, no-op overhead, invalid distributions and reinstall behavior.
The full native verl V1 PPO loop passes with classic FSDP, vLLM HTTP rollout,
native GRPO loss and optimizer, and the single enable flag. Step one verifies all
32 response-token scores exactly at temperature 0.7; native difference max/mean/std
are also zero. The gradient norm is 9.77495575 and the optimizer learning rate is
1e-6. This is a real nonzero update on the tiny fixture, not a 35B endurance claim.
Receipt: `verl/ppo/native-r6.json`; detailed report: `verl/REPORT.md`.

Two harness failures preceded the final PPO pass: the tiny tokenizer needed native
Qwen newline/im_end tokens, and the externally managed Ray cluster inherited an
incompatible cuDNN search path. The dedicated repaired tokenizer preserves the
vocabulary size and symlinks unchanged checkpoint weights; shared oracle files
are untouched. The launcher forwards the sourced library path to fresh workers.
All owned test GPU processes exited naturally after the successful driver exit.

Unsupported configurations still refuse explicitly. Classic FSDP CPU offload and
`reshard_after_forward=False`, FSDP hybrid sharding, and advanced parallel/training
modes without certificates are not admitted. Functional integration coverage does
not imply support for every native configuration.

## Expanded verl backend matrix — in progress

Twelve Qwen3.5-9B lanes are being tested: classic FSDP, FSDP2 and Megatron
training, each with vLLM and SGLang rollout, in eager and captured decode modes.
Each lane must complete two native GRPO steps with nonzero finite gradients
and exact independent rollout/trainer scores, including after the first update.
As of 2026-09-09, three lanes pass: Megatron/vLLM graphs, FSDP2/vLLM graphs,
and FSDP2/SGLang graphs, with 259,681 exact response-token comparisons in total.
Classic FSDP/SGLang graphs remains RED: both attempts failed GPU memory admission
during actor training at batch32/minibatch16/n4. Removing one full-vocabulary
FP32 backward temporary preserves gradients bitwise and passes all 24 logprob GPU
checks, but the retry still exhausted memory while converting forward logits to
FP32 (about 7 GiB requested with 6 GiB available). No completed step is claimed.
Eight lanes remain pending. The user deferred this memory issue while requesting
a 35B trial; the failed logs and receipts are retained.

The 35B trial is being prepared under `/mnt/local_storage/verl-qwen3.5-35b/`:
Qwen3.5-35B-A3B Base, Megatron TP4/EP4/ETP1/DP1, SGLang TP4 graph decode,
CPU-offloaded precision-aware Adam, two GRPO steps on healthy GPUs 0/2/5/7.
This is a training smoke, with no optimizer checkpoint certification claimed.

Results live under `/mnt/local_storage/verl-backend-matrix/`. Pending lanes are
not certified. These tests do not cover every parallel layout or training option.
Longer endurance, checkpoint/resume, recovery and performance work remain required
before a broad production sign-off.

## verl SGLang + Megatron 9B training

Native and IsoExec Qwen3.5-9B GRPO runs each completed five steps with finite,
nonzero gradients on every step, verified from their uploaded W&B histories.
Both use the native GSM8K example, batch32/minibatch16/n4, temperature0.7,
Megatron TP2/DP2, two SGLang TP2 replicas, full recomputation, idle offload, and
decode CUDA graphs on healthy GPUs0/2/5/7. Only the enable flag and run/output
identity differ in the user configuration. No commits or pushes were made.

[Native run](https://wandb.ai/zander-jiang/verl-qwen3.5-9b/runs/native-9b-20260908) and [IsoExec run](https://wandb.ai/zander-jiang/verl-qwen3.5-9b/runs/isoexec-9b-20260908-r2). IsoExec checked all
210,545 response-token raw logprobs exactly before optimizer updates,
including rollouts from updated weights. Native probability difference max was
0.384240746; IsoExec's native probability-difference metrics and
strict raw-logprob difference were zero on all five steps. Native probability
metrics use exp(logprob), so these are distinct comparisons.

Warm steps2–5 averaged 55.529s native and 69.308s IsoExec;
aggregate throughput was 241.613 versus 191.333
prompt+response tokens/s/GPU (IsoExec21% lower). Peak allocated memory was
61.976 versus 55.436GiB. IsoExec actor updates were
faster; generation and weight transfer were slower. Different runtime dependency
profiles, hybrid cache posture and sampling streams limit attribution. Native GDN
required FlashInfer0.6.18/CUTLASS4.6.2, while IsoExec preserves certified4.5.2
RMSNorm rounding. Five steps establish functional bringup, not learning quality
or a robust performance distribution. Generation and weight-transfer profiling
are the next performance actions.

This run required adapter fixes for logical ETP placement, shared CUDA device
visibility for symmetric memory, SGLang assigned-device discovery/launcher API,
atomic cuBLASLt library links, and Megatron recomputation context restoration.
The baseline predates the generic recomputation-context repair. CUTLASS4.6.2
caused a correctly rejected0.349227 raw-score mismatch; input-level diagnostics
isolated RMSNorm rounding. IsoExec now pins/refuses incompatible DSL versions.
No numerical kernel arithmetic or golden traces were changed.

A five-step trial with all-zero gradients is retained in W&B as
`isoexec-rejected-zero-grpo-signal`, not accepted as training. SGLang defaulted all
unseeded deterministic requests to42, collapsing each group of four GRPO responses.
The integration now derives distinct streams from rollout.seed and request ID,
preserving explicit seeds. The corrected run above has nonzero gradients on all
five steps. Captured evidence confirmed32 groups of four identical responses in
the earlier trial.

New targeted checks pass: placement3, toolchain3, atomic link2, sampling seed2
CPU regressions, and2 GPU recomputation tests with exact gradients and context
restoration on success/exception. Fresh M2 tiny-MoE and9B gates pass; M0 traces
match105 and665 entries respectively. Tiny includes forward/backward smoke;9B
is scoring-only. This does not rerun or replace the full historical matrix.
The rebuilt wheel verifies506 source/resource files byte for byte and the DSL pin.

Detailed configuration, phase timings, dependency/source receipts, rejected
trial evidence and gate results are under
`/mnt/local_storage/verl-qwen3.5-9b/`; start with `REPORT.md` and `ENVIRONMENT.md`.
The report is attached to both accepted W&B runs. Existing carried limitations
below remain open.

## Standalone performance check

Five fresh processes on H100 GPU5 used the M8 batch (packed lengths
512/1024/2048, 3,584 tokens), three warmups and eight timed iterations each.

| Phase | Standalone median ms | M8 median ms |
| --- | ---: | ---: |
| Logits forward | 180.336 | 181.567 |
| Scoring | 182.888 | 184.037 |
| Forward/backward | 480.129 | 484.063 |

All five runs retained the M8 peak allocation of 55,474 MiB. No extraction
regression is observed in these measurements. The baseline comes from an earlier
session, so the small timing differences are not a controlled speedup claim.
Receipts: `perf-9b-r1.json` through `perf-9b-r5.json`; summary
`perf-9b-summary.json`, all under `/mnt/local_storage/isoexec-bringup`.

Existing projection-consumer copies, address-dependent MLP staging and shared
expert concatenation recorded by M8 remain visible performance work. The new
bounded FSDP export and SGLang IPC receipts account for their added transport
copies explicitly; this report makes no blanket copy-free claim.

## Carried limitations

The original v4 status record (`SkyRL-IsoExec/V4-STATUS.md` in the original workspace) remains the record for prior
certification. Its production follow-up fixed mixed-dtype precision-aware gradient
norm/clipping; that earlier NaN defect is not still claimed as an open step failure. This
extraction does not turn its carried reds green: GPU ECC faults on 1/3/4/6,
pinned Megatron precision-aware and CPU-offloaded optimizer checkpoint defects,
9B GDN backward nondeterminism, uncertified MTP training, hybrid prefix-cache
limitations, and outstanding kernel/parallel conformance lanes still apply.

The prior 35B DAPO run `v41r30908` completed four steps with exact score agreement
before failing during rollout five with a contained CUDA error. Its W&B terminal
state is not proof of a successful training completion. No replacement training
run has been launched by this extraction task.
