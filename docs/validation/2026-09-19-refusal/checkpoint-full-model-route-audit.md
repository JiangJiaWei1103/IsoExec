# Full-model checkpoint/provider route audit

Bounded source-only review of `/mnt/local_store/refusal-work-20260919/IsoExec-production`; no source edits, imports, GPU work or instrumentation. Paths below are relative to that snapshot's `isoexec/` unless stated otherwise.

## Conclusion

The stale checkpoint alias bypasses the intended recompute TLS wrapper, but this audit found **no confirmed active non-MoE forward provider that consequently switches from the contracted GEMM to native aten mm/bmm**. The CPU regression proves that a custom-autograd forward can observe the wrong scope; it does not establish that such a forward actually calls scoped aten GEMM in the production model. The real MoE GPU probe was also clean. Do not present this wrapper fix as the demonstrated cause of the step-13 router-replica discrepancy.

## Scope and mechanism

The production baseline records `recompute_granularity=full`, `recompute_method=uniform`, `recompute_num_layers=1` (`wandb-4jb7eaem.json`, actor settings around lines 97–102). `runtimes/megatron/host.py:495–508` checkpoints one decoder-layer span at a time. Embedding and final norm/head lie outside this loop; head execution is around lines 565–570.

Installed MCore `tensor_parallel/random.py:645–647` invokes the recompute closure under `torch.enable_grad()`. In `ops/mm/mm_fwd_scope.py:91–99`, either positive recompute TLS depth **or enabled grad mode** selects batch-invariant kernels. Hence a normal Python layer's `torch.mm` is still protected even if the TLS wrapper was bypassed. The gap requires a nested `autograd.Function.forward` or explicit `no_grad` region (which disables grad mode), followed by an ordinary scoped aten `mm/addmm/bmm` call. The regression supplies exactly that context and probes the predicate, but does not run a production GEMM binding.

## Active subgraph routes

| Subgraph | Concrete route | Effect of missing recompute TLS on the inspected forward |
| --- | --- | --- |
| Attention/GDN input projections; dense/other ordinary projection bindings | `runtimes/eager/host.py:207–236`: `_MmFn.forward` calls `_mm().matmul_persistent(x,w.t())` directly | Bypasses the scoped aten predicate entirely. The provider is pinned cuBLASLt for admitted BF16 shapes or its previous explicit Triton provider (`ops/mm/mm_cublaslt.py:495–524`). This is not the native aten cuBLAS fallback. |
| TP output projections (attention o-proj, GDN out-proj, shared/dense down-proj) | `runtimes/parallel.py:1007–1040`: custom Function calls `pik.linear.row_parallel_linear`; `ops/collectives/pik/linear.py:58` calls `ti_gemm`, then fixed tree reduction | Explicit leaf-tree kernels, not aten mm/bmm scope. The deliberate `aten.mm.out` calls in the custom Function's **backward** are outside the recompute-forward issue. |
| GDN recurrent core | `runtimes/eager/host.py:376–382` selects SM90; `ops/gdn_sm90/integration.py:67–74` custom `_Core.forward` calls `ops.prefill` | Direct SM90 extension recurrence. No ordinary aten mm/bmm forward was found. FLA's separate gradient recomputation occurs in actual `_Core.backward` and is not enclosed by the layer checkpoint forward wrapper. |
| Short convolution | `ops/conv_sm90/ops.py:191–203`: `_ConvFn.forward` calls `varlen` and the owned convolution extension | No matrix-multiply provider dispatch. |
| RoPE and fused QK normalization/RoPE | `ops/rope_sm90/ops.py:82–86,130–150`: custom forwards call owned extension or elementwise/reduction recipe | No ordinary mm/bmm call in the reviewed paths, including the fallback recipe. |
| RMS, residual RMS, gated RMS norms | `ops/norms_sm90/ops.py:29–38`: direct extension entry; C++ autograd implementation owns normalization | Reduction/elementwise kernels, no aten GEMM route. |
| Softmax attention core | `runtimes/eager/host.py:330–347` calls `TorchVarlenCoreAttn`; `ops/attention/megatron_varlen_attn.py:233–263` invokes varlen FA3 entry | Installed torch `nn/attention/varlen.py:379` calls `_flash_attention_forward_no_dropout_inplace`; the alternate varlen entry calls `_flash_attention_forward`. No ordinary bmm fallback is in this selected route. |
| Packed projection aliases, column splitting, TP byte movement | `ops/mm/packed_proj.py:154–180`, `common/linear.py:47`, `ops/collectives/tp_bytes.py` | Views, copies, byte movement and corresponding backward bookkeeping; no forward GEMM. |
| Router score (already covered by the MoE probe) | `common/moe/layer.py:194` calls plain `route_score`; `runtimes/eager/host.py:420–428` calls `torch.mm` | Recompute outer grad mode is enabled, so the predicate returns batch-invariant even without TLS. This accounts for why the stale alias need not perturb the isolated MoE forward. |

The common reference table includes other paths such as MLA BMM, but it is not the bound production Qwen3.5 SM90 table. Those references do not establish a production opportunity. MTP, speculative decoding, unsupported architectures or a future custom op cannot be substituted for the actual run configuration.

## What the regression and GPU probes establish

The fresh-process regression exercises the actual host layer loop and span closure, actual recompute-wrapper installation, and CPU reentrant autograd with only the CUDA/RNG-specific checkpoint entry substituted. Its custom Function sees `(graph-task=True, batch-invariant=False)` before the fix and `True` afterward; actual backward remains outside the forward scope. That is meaningful coverage of late installation and the wrapper contract. It is **not a demonstration that an active current model op has the same aten dispatch dependency**.

The engine agent's frozen-snapshot probes additionally confirmed the stale alias on eight ranks but found six clean checkpointed MoE cases, bitwise equal whole-MoE outputs, and zero native mm/BMM calls during those original/recompute forwards. This audit's non-MoE source routes are consistent with that negative result. Full-transformer GPU telemetry has not been supplied by this audit, so runtime paths not established by source inspection remain unmeasured. No new GPU validation was launched.
