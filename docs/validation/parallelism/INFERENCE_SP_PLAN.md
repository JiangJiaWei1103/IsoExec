# Inference sequence parallelism: source-confirmed extension

Status: **IMPLEMENTED / LOCAL_AND_PSC_CPU_CHECKED / AWAITING_FABLE_AND_H100**, 2026-09-19.

Latest scope: this PR retains Model Runner V1. V2 migration and inference CP/TP+CP
are explicitly deferred; topology/admission refuses inference PCP or DCP >1.
Trainer CP is unchanged. New qualification uses ONE optimizer update and exactly
two compared/acknowledged versions: W0 sync/ack/compare -> update -> W1 sync/ack/compare
-> stop. The validation runner still needs that terminal comparison before submission.
The user requested checking vLLM source and supporting inference SP if it exists. This adds
feature implementation to the previously approved F2-F4 structural refactor. The old 30-60 minute
remaining estimate applied to F2-F4 review only, not this extension. Hold the single final Fable
review until the expanded patch is ready; the prepared F2-F4-only review prompt must be refreshed.

## What vLLM actually provides

The installed PSC vLLM reports `0.28.0`; inspected source files were copied read-only from its
actual environment, not inferred from a wheel filename or Ascend documentation. Snapshot:
main campaign's excluded `refactor-2026-09-19/vllm-sp-source/`.

1. `config/compilation.py:129` defines `PassConfig.enable_sp`, requiring TP>1.
2. `config/vllm.py:1430-1459` disables it for TP1 and applies a hidden-size/device threshold if
   `sp_min_token_num` is unset; an explicit threshold can force it for a small test model.
3. `compilation/passes/pass_manager.py:161` installs `SequenceParallelismPass`.
4. `compilation/passes/fusion/sequence_parallelism.py:498` rewrites an all-reduce plus RMSNorm
   into reduce-scatter, local RMSNorm and all-gather. It requires full-graph compilation, not
   arbitrary piecewise subgraphs. This is norm-based SP, not merely MoE token distribution.
5. `v1/worker/gpu_model_runner.py:3594` rounds scheduled tokens to a TP multiple when SP is
   enabled; the dispatch path at 4098/4114 preserves and checks that padded shape.
6. `config/parallel.py:673` also has `use_sequence_parallel_moe`, used by the native Qwen3.5 MoE
   implementation. This is a distinct path and must not be counted as norm-SP qualification.

Official source counterparts:
[SP implementation](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/compilation/passes/fusion/sequence_parallelism.py),
[pass config](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/config/compilation.py),
[resolved config](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/config/vllm.py),
[V1 runner](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/worker/gpu_model_runner.py).
Line numbers above are from the installed files; web rendering may strip blank lines.

**Correction to the earlier support table:** standalone SP at TP1 is still not a valid row,
but that does not mean inference has no TP+SP feature. The original I03 remains SPEC_BLOCKED;
add a separately named inference TP+SP case rather than silently redefining I03.

## Why a config-only change is insufficient

The current IsoExec registration selects its own unified-model wrapper and forces compilation
mode NONE (`runtimes/vllm/registration.py:200`). The wrapper executes `core_model.forward`, not
the native model graph on which vLLM's SP pattern pass operates. Current `Placement.sp` also
explicitly permits trainer-side TP only (`schema/run.py:117`), and the parallel table installs
sequence-gather projection inputs only under the trainer branch.

Consequently, an `enable_sp=true` banner, or extra runner padding by itself, would be a false
positive. Enabling native Inductor lowering without first preserving IsoExec's numerical
contract is not an acceptable shortcut either.

## Implementation direction and unresolved invariants

Prefer reusing IsoExec's fixed-tree sequence layout in its vLLM host, with vLLM retaining TP
group ownership, scheduling, KV-cache metadata and sampling. This would provide inference SP
semantics through the IsoExec host, not certify native Inductor's SP rewrite. Do not claim the
latter unless that compiled path is separately implemented and proved.

Before code changes, complete the following producer-to-consumer mapping:

- **Opt-in and resolved state:** one explicit package-owned request, default off; do not confuse
  automatically resolved native pass settings with a request that the IsoExec model actually
  honored. Record the real layout in placement/topology and reject unsupported combinations.
- **Input ownership:** distribute the engine's actual padded token stream across TP ranks;
  retain actual-token count, global order and vLLM's attention/slot metadata. Test one token,
  odd token counts and a rank whose chunk contains only padding.
- **Block boundaries:** local residual/norm activations, gather before operations that require
  full token input, fixed-tree reduce-scatter at row-parallel outputs. Engine projections with
  fewer KV units than TP ranks remain replicated correctly; trainer-specific below-unit
  sharding cannot be copied blindly.
- **MoE:** existing expert dispatch expects a gathered stream. Preserve gather/scatter boundaries
  if later included; norm-SP proof does not certify vLLM-native MoE sequence distribution.
- **Output ownership:** restore full token order before vLLM indexes sampled hidden rows. The
  LM head must not apply sequence gather a second time after receiving globally selected rows.
- **Numerics and state:** retain fixed reduction order, parameter layout, weight stream identities,
  version acknowledgement and prefix/sleep semantics. Do not change shared trainer-SP behavior.
- **PP:** current intermediate tensors carry full token streams. First qualify TP+SP at PP1;
  refuse or separately qualify PP combinations rather than changing that boundary implicitly.

Only source-backed invariants should become admission rules. Feature installation without
reachable forward execution is not a PASS. The implemented route is initially QUALIFYING, not
production ADMITTED: TP2, PP/DP/EP/PCP/DCP1, one engine, dense attention-only, no capture/prefix cache.

## Implementation checkpoint

- `IsoExecConfig.engine_sp` is default-off. SkyRL's existing
  `engine_init_kwargs.compilation_config.pass_config.enable_sp` reaches that package-owned option;
  no new SkyRL production code is needed for this feature.
- `runtimes/vllm/sequence_parallel.py` coordinates the actual layout and V1 runner padding.
  The host scatters once before local norms, uses fixed-tree reduce-scatter projection outputs,
  then restores full hidden rows before vLLM selects samples. The head explicitly avoids a second
  token gather. Native Inductor SP is not enabled or claimed.
- `Placement.sp` now expresses an engine layout; host-specific admission still limits the only
  new row to an explicit qualification run. No SP row is graduated without H100 evidence.
- The real host's `forward` and `compute_logits` methods run over two CPU Gloo processes in the
  new test, using existing CPU twins for CUDA leaf GEMM/tree launch only. KV1/KV2, singleton,
  odd/even counts, reordered sampled rows and actual per-layer norm shapes are checked.
- Local related suite: **321 PASS / 6 native-dependency skips**. The independent offline SP
  verifier has **9 PASS**, including missing version/rank/phase, wrong ownership, full-size norm,
  duplicate and malformed record rejection. These are not H100 kernel qualifications.
- Frozen PSC container at IsoExec0d0533d/SkyRL94a47bc9: **325 package PASS, 128 SkyRL
  PASS, 4 dataflow PASS**. Stronger actual-token/NaN-padding test06c6361 passed locally;
  its product bytes match0d0533d. These suites overlap and are not GPU qualifications.
- New case `I-SP-TP2` preserves C15-a02's A-tiny fixture/revision/prompts, but uses trainer TP2
  SP off and inference TP2 SP on, one engine with `max_num_seqs=1`. That forces actual singleton
  decode and a padding-only rank; no reliance on random scheduler batching. Its 75-minute maximum
  is 5 SU. The case is prepared but NOT submitted.

## Verification / cost impact

CPU first: opt-in off parity, invalid TP1/type/shape refusal, per-rank norm input shapes,
unequal/padded token round-trip, rank-ordered all-gather, fixed-tree SP-off vs SP-on raw-bit
forward equality, final-hidden reconstruction before sample selection, no double head gather,
and all existing trainer-SP tests if shared binding code changes. Test real host methods, not
only a config helper returning True.

Initial H100 target: **2 H100**, existing A-tiny attention-only fixture, trainer TP2 with SP off
and inference TP2 with SP on, colocated; one optimizer update/two compared weight versions. This minimizes
GPUs and isolates the new engine layout against an already qualified trainer TP path. It is not
a claim of released MiMo, inference-only serial-trainer placement, GDN, MoE, PP or CP support.
Suggested maximum: 01:15:00, **5 SU**, subject to fresh config/memory preflight and the 100-SU floor.
If an implementation changes shared trainer binding behavior, add only its source-affected
smallest trainer-SP regression, explicitly costed before submission.

Require evidence that each TP rank actually processes distinct norm token slices during both
prefill and decode, including non-divisible actual-token counts. Native heuristics must not
silently disable the measured SP path. Full-vocabulary raw-bit equality, complete row/key/slice
coverage, preserved sampled-token values, one-bit pre-optimizer refusal and clean termination
remain mandatory. Keep gate + independent saved-array verification + hashes + exact source/env
and reproduction manifests. Commit/push each coherent implementation and each qualified case.

The five F2-F4 regression envelopes in `REFACTOR_PROGRESS_2026-09-19.md` remain a separate impact
set. Consolidate overlapping tests only after the final combined diff and Fable adjudication;
do not spend GPU SUs before the expanded implementation and review are ready.
