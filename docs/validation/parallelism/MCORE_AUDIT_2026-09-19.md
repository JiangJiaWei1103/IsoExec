# MCore version audit — 2026-09-19

Status: **SOURCE_AUDITED_WITH_SCOPE_LIMITS**. This is a read-only source audit, not a new GPU qualification or an all-green compatibility-suite result. No installed package, production code, version pin, or queued job was changed.

Here, the stage-module **ABI** means the Python methods, attributes, constructor arguments and callbacks exchanged between IsoExec and MCore. This audit does not certify a C++/CUDA binary ABI. **Source-equivalent** means the inspected code follows the same branch under the recorded campaign configuration; it does not mean every possible MCore feature or gradient is bitwise equivalent.

## 1. The version mismatch is intentional dependency selection, not observed environment drift

Three independently read records agree:

1. SkyRL `7bf1dfa6:pyproject.toml:485-494` pins Bridge `8e5f0e13b7dff8a951c6676e2f7b4a1853a34845` and MCore `b3393bbb0b223223ee3f8becf95f408d231d0036`.
2. PSC's installed `megatron_core-0.20.0+b3393bbb0.dist-info/direct_url.json` names that exact MCore commit, not merely version `0.20.0`. The saved S1 receipt independently records `0.20.0+b3393bbb0` and Bridge `0.7.0+8e5f0e13`.
3. NVIDIA's Bridge gitlink at the pinned Bridge commit points to the same MCore commit. [Pinned Bridge submodule](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/8e5f0e13b7dff8a951c6676e2f7b4a1853a34845/3rdparty)

IsoExec's own standalone bootstrap still pins the release distribution `megatron-core==0.19.0` (`tools/bootstrap_env.py:50`). The existing `MCORE_VERSION_VERIFIED="0.19.0"` and `test_host_cpu.py:673` encode that older baseline. Consequently the observed failure is a conflict between two version-validation records; it is not itself a reproduced parallelism execution failure. It remains a real failing test and must not be silently ignored.

The installed source was compared to NVIDIA's published PyPI **0.19.0 sdist**, SHA256 `9c967f86ba8e52c6cc96341d5f0a96d639cc4a5563275c46228a8de8ccd3ab9f`. This is an explicit comparison baseline, not a claim that every historical source checkout calling itself 0.19.0 had identical bytes. [Publisher metadata and digest](https://pypi.org/pypi/megatron-core/0.19.0/json)

## 2. Surface and behavior checked

The saved AST comparison covers 34 selected functions/classes and six configuration dataclasses, including inherited `ModelParallelConfig`. All 34 exist in both sources; 19 have identical ASTs after removing docstrings. Signature matching or AST identity alone is not the semantic verdict: the changed paths below were read together with IsoExec/SkyRL callers and configuration guards. Source line numbers in this table refer to installed MCore commit `b3393bbb`.

| Boundary | Evidence and scoped conclusion |
| --- | --- |
| Stage construction, PP layer count/offset | `MegatronModule.__init__`, `set_is_first_microbatch`, `get_num_layers_to_build`, `get_transformer_layer_offset`, and `make_viewless_tensor` have unchanged normalized ASTs. IsoExec supplies explicit `pp_rank` and rejects custom PP/VPP layout. Existing container host tests exercise these objects. |
| Packed rows and checkpoint objects | `PackedSeqParams` adds optional `cp_scatter_cache=None`; fields read by this adapter remain present. `ShardedTensor.from_rank_offsets`, `ShardedTensorFactory`, and replicated checkpoint-helper bodies are unchanged. The TP checkpoint helper changes only its GTP-parameter branch. This does **not** qualify optimizer resume. |
| Process-group ownership | `ProcessGroupCollection.use_mpu_process_groups`, `setup_process_groups_for_ddp`, and `setup_process_groups_for_optimizer` have unchanged normalized ASTs. IsoExec passes its explicit group collection (`host.py:270,1306,1316`). |
| Finalizer | `distributed/finalize_model_grads.py:560` now receives GTP groups explicitly and asserts group sizes when GTP is active. Campaign carrier config uses default GTP/expert-GTP size 1; IsoExec's tensors are not GTP-rematerialized. The ordinary DP-finish then TP-gradient-reduction order remains; `_allreduce_non_tensor_model_parallel_grads` is unchanged. This does not certify GTP. |
| Optimizer group alignment | `optimizer/__init__.py:1004` adds optional `param_group_process_group=None`; helper calls pass it through to `all_gather_object`. IsoExec does not supply it, so `None` retains WORLD alignment. Existing arguments, dense/expert split and distributed-Adam wrapper remain valid. The new MFSDP-v2/emerging-optimizer branches are not this campaign. |
| fp32 router shards | `optimizer/distrib_optimizer.py:347` now applies `model_param.detach().view(...)` to fp32 shards. IsoExec's older leaf repair (`host.py:1229`) skips already-leaf tensors, rather than detaching a second incompatible object. This explains why the historical workaround must not be assumed necessary on every version; it does not prove CPU-offload qualification. |
| DDP buffers | New readiness callbacks apply when `overlap_param_gather=True`; this campaign sets it false. `param_sync_via_bucket_group` is true under the existing distributed optimizer. New LayerWise/MXFP8 paths and mixed-owner bucket partitioning do not apply to ordinary parameters owned by one Adam optimizer. |
| Schedule and loss | No-pipeline changes reset optional fine-grained activation-offload state; that feature is off here. Non-interleaved PP specializes grad-sync ownership for `MultiModulePipelineCommunicator`; this path uses the ordinary communicator. `forward_step_calc_loss` is unchanged; `forward_step`/`backward_step` body diffs are empty, while new telemetry decorators explain AST differences. |
| Recompute / RNG | The normal checkpoint forward body is unchanged. Its backward adds an exception for graph capture; eager mode keeps the previous condition. RNG initialization adds GTP arguments, but SkyRL calls only `model_parallel_cuda_manual_seed(seed)`, preserving default lookup. This does not qualify graphs, GTP or a new recompute workload. |
| Gradient kernels | `optimizer/clip_grads.py` retains the applier/scale/norm symbols that IsoExec's dtype grouping uses; changes allow bf16 ordinary gradients and correct GTP structural-zero counts. This campaign's recorded optimizer uses fp32 main gradients, precision-aware mode off, and no GTP. No new backward-numerical equivalence claim is made. |

The full changes include new defaults/fields for Muon, SOAP, MFSDP-v2, GTP, attention/linear CP variants and quantized paths. They are not automatically admitted by this audit. Model execution under IsoExec is not MCore's native transformer implementation, so a new native-layer option is not evidence that IsoExec implements it.

## 3. What the existing runtime evidence actually covers

Re-read C16-a02 `run.log:313,345,348,2013,2143` and S1-a01 `run.log:322,354,357`:

- `overlap_param_gather=false`;
- `optimizer_cpu_offload=false`;
- `use_precision_aware_optimizer=false`;
- C16's runtime optimizer is bf16 Adam with fp32 main gradients, distributed optimizer enabled, LayerWise optimizer disabled.

The earlier PSC container report is still **137 PASS / 1 FAIL**, with the version equality being the failure; the separate SkyRL suite is **28 PASS**. These are preserved results, not tests rerun by this audit. The H100 receipts remain exact-case evidence for their own source pairs. They do not establish CPU offload, precision-aware optimizer, graphs, GTP, MFSDP-v2, general resume or every 0.20.0 build.

## 4. How to close the remaining test failure without hiding it

Recommended follow-up, **not implemented in this read-only pass**:

1. Keep the standalone 0.19.0 baseline instead of globally replacing it with 0.20.0 or accepting `>=0.19`.
2. Record the separately audited SkyRL profile by the exact MCore commit and matching Bridge pin, together with its existing evidence and scope limits. A version string alone is insufficient; two source trees can use the same `__version__`.
3. Make the compatibility check select/verify the appropriate explicit profile, while retaining symbol, configuration-field and stage-module assertions. Negative tests must reject an unknown 0.20 commit, contradictory provenance, and a mismatched Bridge/Core pair. A missing or opaque provenance record must remain unverified, not inferred from a wheel filename.
4. Run CPU tests plus the same safe PSC container compatibility suite with no deselection of the currently failing assertion. Require a completed exit-zero report and preserve both the pre-fix and post-fix outputs. If only validation metadata/test selection changes, no H100 rerun is justified. If adapter calls, gradients or actual dependencies change, use the impact matrix in `REFACTOR_PLAN.md`.

Until that validation-record change and its tests are complete, retain `COMPATIBILITY_SUITE_INCOMPLETE`. No broad 0.20 support claim, installation downgrade, queue restage, or refactor follows from this document.

## 5. Reproducibility

Excluded evidence: `test_examples/parallelism/review-2026-09-19/mcore-audit/` contains the downloaded installed-source archive, published 0.19.0 sdist, publisher hash metadata, Bridge gitlink response, AST comparison and checksums. `../compare_mcore_surface.py` performs the comparison without importing MCore, torch, Ray or CUDA.

After extracting the two archives into separate local temporary directories:

```bash
python compare_mcore_surface.py BASELINE/megatron/core INSTALLED/megatron/core
python compare_mcore_surface.py BASELINE/megatron/core INSTALLED/megatron/core \
  --diff get_megatron_optimizer DistributedOptimizer._build_model_and_main_param_groups
```

Primary evidence: actual PSC package provenance/source, current SkyRL dependency pins, current IsoExec host/compatibility code, the named immutable runtime receipts, [NVIDIA's pinned MCore source](https://github.com/NVIDIA/Megatron-LM/tree/b3393bbb0b223223ee3f8becf95f408d231d0036), and the publisher/submodule links above.
