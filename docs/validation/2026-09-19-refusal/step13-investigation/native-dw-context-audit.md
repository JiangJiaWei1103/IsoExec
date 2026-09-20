# Native router dW execution context

Initial read-only audit, followed by authorized GPU probes after production `sckdzlus` exited. **Late workspace pinning is a reproduced startup defect: it changes effective workspace sizes, selected GEMM implementation and router gradients for identical operands.** Both contexts remain byte-identical across all eight ranks in these tests, so this does not establish the cause of the historical rank2/6 split. No concrete native workspace/handle lifetime race was found. Runtime source remained unchanged during the comparison.

The installed Torch reports commit `7f2583984d5763eb5ffefa2e546f43feef2ddbc1`. Implementation sources absent from the wheel were fetched at that exact commit into `/mnt/local_store/refusal-work-20260919/native-dw-context-source/`; installed headers were read directly. This is source review, not proof of every instruction executed by the installed binary.

## Handles, workspace and streams

PyTorch reserves a handle per host thread/device; it is not handed to another live thread. Its workspace maps are also thread-local and indexed by `(device, CUDA stream)`. Allocations are retained by `DataPtr` in those maps. cuBLAS and cuBLASLt normally share a workspace map on non-FBCODE CUDA builds, but only within that thread/stream identity. Same-stream kernels are ordered; different streams/threads receive different workspace entries. The CUDA Lt handle aliases the thread's BLAS handle without classic-handle setup, because Lt receives its stream and workspace explicitly. Classic cuBLAS rebinds stream/workspace on each acquisition. These rules do not support an ordinary concurrent-autograd shared-workspace race. [Exact handle/workspace implementation, lines123–139,192–201,288–339,342–446](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/aten/src/ATen/cuda/CublasHandlePool.cpp).

Installed `torch/include/ATen/cuda/detail/DeviceThreadHandles.h:81–113,153–174` confirms per-thread handle reservation/release. `CublasLtUtils.h:102–111` holds a borrowed workspace pointer whose owning map outlives the GEMM. IsoExec/SkyRL/Megatron source searches found no production calls to workspace-size override or workspace-clear APIs. Size environment variables are parsed lazily and cached; a future context receipt should record effective sizes, not just environment strings. Historical effective sizes were not recorded. The startup reproduction below measures the same source order in fresh processes.

Autograd selects the consuming node's recorded stream, waits on incoming gradient events, and runs the node under a stream guard. Its input buffer records cross-stream tensor use with the allocator and waits before accumulation. Reentrant checkpointing can use different host workers, but does not itself bypass those protections. [Engine lines1064–1100](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/torch/csrc/autograd/engine.cpp), [input buffer lines326–390](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/torch/csrc/autograd/input_buffer.cpp).

Production PP1 scheduling serializes each microbatch's forward/backward (`site-packages/megatron/core/pipeline_parallel/schedules.py:788–835`). Router probability-gradient reconstruction uses synchronous API calls before returning its tensor (`isoexec/runtimes/parallel.py:1366–1373,1407–1414`). The scopes do not establish correctness of an arbitrary custom kernel that independently violates stream ordering; no such violation was identified here.

IsoExec's pinned forward cuBLASLt extension has its own handle and workspace slots (`isoexec/ops/mm/csrc/cublaslt_pinned.cpp:60–112`). Those are distinct from ATen's native router-dW workspace. Their slot-concurrency contract should not be confused with a demonstrated native workspace alias.

## Backend selection and two recovery layers

`isoexec/ops/mm/mm_fwd_scope.py:90–112,128–133` routes a positively identified real backward to `aten.mm.out`. Graph-task detection failure, recompute TLS, or enabled grad mode instead select the batch-invariant branch. The native call allocates its own output. **Any Python-visible native exception is caught and retried through the invariant implementation without recording the exception.** That is an existing concrete route-change mechanism, not evidence it fired historically.

Inside ATen, preferred cuBLASLt requests a heuristic using shape, strides, operand/output alignment, compute type and available workspace. A failed Lt matmul or absent heuristic emits a warning, returns failure to its caller, and can recover through classic cuBLAS successfully. The Python wrapper then sees no exception. FP32 has no half/BF16 reduction-scheme mask; workspace configuration alone does not prove a universally fixed FP32 reduction algorithm. [Exact CUDABlas source, lines252–423,430–460,1181–1185,1210–1213](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/aten/src/ATen/cuda/CUDABlas.cpp).

Thus byte-identical operands alone are insufficient evidence of identical executed backend/context. A rank-local recovery could change accumulation order. No actual differing output from either recovery path, native concurrency fault, or rank-specific algorithm was demonstrated by this audit. The all-K sweep establishes equality for its synthetic operand population and tested context; its native-call count is not a per-call proof that Lt never internally recovered. The representative profile identifies only its profiled8192-token execution.

## Historical warning evidence and its limits

The eight requested historical trainer workers' Ray `.err`/`.out` files still exist under `/tmp/ray/session_latest/logs/`, for PIDs1100474,1100757,1100756,1100758,1100760,1100761,1100763,1100762. They contain startup messages only. `SkyRL/skyrl/backends/skyrl_train/workers/worker.py:108–113` invokes `skyrl/train/utils/ray_logging.py:27–37`, redirecting both file descriptors to the shared infrastructure log. Driver-log absence alone would be insufficient.

The retained `/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/logs/infra-260919_102902.log` (8,885,383bytes) also contains no ATen recovery warning, workspace/context warning, or AccumulateGrad stream-mismatch warning matching the reviewed implementations. The driver log and live short/long/all-K probe logs contain no Lt-to-classic recovery warning either. The all-K probe does contain PyTorch's primary-context initialization warning, followed by a clean test; that warning alone is not a numerical fault.

Reviewed active IsoExec/Megatron/SkyRL code has no global warning-ignore rule; found ignores were FSDP-only or vLLM SyntaxWarning-only. Startup UserWarnings survived in every historical worker stderr. However, historical `PYTHONWARNINGS`, runtime warning filters/registries and every dependent library's transient filter state were not archived. Absence of a retained warning is evidence against an observed recovery, **not proof that no fallback occurred**. The outer IsoExec exception fallback has no warning at all.

## Smallest useful next capture, if a boundary fails

First use the running update audit to identify whether divergence begins before finalization, in owned reduced gradients/state, or after the optimizer. A native-dW capture is justified only for the backward/accumulation branch.

For the affected router, preserve actual FP32 x, dlogits, raw dW and pre/post accumulated gradient, together with microbatch ordinal, graph-task ID, recompute depth, grad mode, host thread, current CUDA stream, shapes/strides/storage offsets/pointers, effective BLAS/TF32/workspace settings, selected Python route and native exception text. Queue snapshots on the producing stream and inspect after backward, acknowledging timing perturbation. This distinguishes operand drift, raw GEMM drift and accumulation drift.

To distinguish **internal** Lt-to-classic recovery, Python exception capture is insufficient. In a separately authorized reproduction, record actual `cublasLtMatmul` versus classic GEMM calls, status, stream, workspace pointer/size and Lt algorithm attributes using a passive library-call trace, without changing selection. Preserve the original warnings too. Matching operand bytes plus a route/algorithm difference is then testable; matching all of those with a differing raw dW would justify a narrower stream/workspace reproduction. No such instrumentation was installed into the active run.

## Targeted startup-order follow-up

**A concrete pin-order gap is exposed.** It is a reproduced configuration discrepancy with a measured numerical effect, and a prior probe-coverage gap. It does not explain the historical rank2/6 split by itself.

The selected initial environments of current trainer PIDs1502079,1502388,1502389,1502392,1502393,1502394,1502391,1502395 have both workspace variables absent, while `ISOEXEC_MM_FWD_ONLY=1` is present. `/proc/<pid>/environ` describes initial environment storage and is not a reliable view of subsequent Python `os.environ` mutations. Only approved keys were read; the receipt is external `native-dw-context-source/startup-worker-environments.json`. `PYTHONWARNINGS` and `TORCH_CUBLASLT_UNIFIED_WORKSPACE` are also initially absent on all8.

The source chain explains why:

1. `isoexec/runtimes/environment.py:9–10` starts with `TRAINER_ENV` and forwards other flag values **only if already present** in the driver's environment. `TRAINER_ENV` (`runtimes/eager/host.py:61–99`) omits both workspace variables. Their defaults in `core/flags.py:1640–1641` do not automatically add them to this dictionary. The production launcher and its sourced environment do not export them.
2. SkyRL `skyrl/train/utils/utils.py:1052–1062,1123–1144` sends that resolved environment to fresh Ray actors. Workspace pinning therefore has not been established at process creation.
3. `isoexec/integrations/skyrl/megatron.py:111` calls `install_trainer_kernels` before model construction. That host installer calls `_install_moe_matmul_invariance()` at `runtimes/eager/host.py:153`, **before** `enable_trainer_batch_invariant()` at line157.
4. The first call reaches `moe_batch_invariant.py:137–139` → `mm_fwd_scope.install():463` → `_self_check():266–291`. The check executes stock `torch.mm` and stock `torch.addmm` on BF16 `[37,65] × [65,43]` tensors with a contiguous43-element bias. The installed ATen `Blas.cpp:158–230,426–452` admits this biased addmm through its Lt interface independently of preferred-BLAS choice; `CUDABlas.cpp:1595` acquires its Lt workspace.
5. Only afterward does `batch_invariant_install.py:25–26` assign the two environment pins, and line40 explicitly select preferred cuBLASLt. The preferred backend is mutable and is set before actual model construction/training; it does not have the same demonstrated stale-static problem.

Torch caches each parsed workspace size in a process-wide function static, separately from thread-local workspace allocations. Late environment assignment does not invalidate that cache. [Exact parser/getter implementation, lines146–235,237–269](https://github.com/pytorch/pytorch/blob/7f2583984d5763eb5ffefa2e546f43feef2ddbc1/aten/src/ATen/cuda/CublasHandlePool.cpp).

The source prediction, subsequently confirmed by all eight ranks in both startup-only and full-sweep tests, is:

| Setting | Host's early native self-check with initially absent pins | Pin supplied before any native GEMM |
|---|---:|---:|
| Classic cuBLAS cached workspace | 33,554,432bytes (32MiB on Hopper) | 131,072bytes (`:16:8`) |
| Lt cached maximum workspace | 1,048,576bytes (1024KiB default) | 1,024bytes (`1` KiB) |
| Later environment strings | `:16:8` / `1` | `:16:8` / `1` |

Function ASTs for `resolved_environment`, `install_trainer_kernels`, `_self_check` and `batch_invariant_install.install` match the preserved failed snapshot exactly; comparison receipt is `startup-source-comparison.json`. Historical initial process environments were not recovered. The identical startup order predicts the discrepancy on every current rank; no rank-dependent early initializer was demonstrated. The existing all-K probe pins both variables before importing Torch and therefore did not measure this host-order workspace context. Full-model probes used the actual host installer order, but did not record effective workspace getters.

More workspace can admit additional heuristic candidates because ATen supplies its effective size to the preference. FP32 leaves the preference's default all-reduction-schemes mask intact. Installed CUDA `cublasLt.h:1910–1928,2095–2097,2530–2541` exposes split-K and in-place/out-of-place reduction schemes. In-place reduction uses counters to order partial results; it is not evidence of unordered atomic accumulation. Neither selecting split-K nor nondeterminism follows from the larger budget alone. [NVIDIA CUDA13.0 reduction-scheme contract](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#cublasltreduction-scheme-t).

### Probe and getter APIs

The existing `isoexec/debug/tools/refusal_investigation/router_dw_probe.py` now accepts:

- `--startup early-pin`: preserves its previous early-pin setup.
- `--startup early-pin-host`: pins before importing Torch, then calls the actual full host installer.
- `--startup host-order`: initially removes both variables, then calls the same full host installer.
- `--startup-only`: records effective settings immediately after installation and exits before the dW sweep.

The no-argument getter APIs are `torch.backends.cuda.cublas_workspace_size()` and `torch.backends.cuda.cublaslt_workspace_size()`, backed by `_cuda_getCublasWorkspaceSize` and `_cuda_getCublasLtWorkspaceSize`. **The probe does not call either before installation:** the getter itself can initialize the lazy parser. `startup-r<N>.json` records initial/final strings, effective sizes and preferred backend; full sweeps also embed this receipt.

The reusable launcher is `isoexec/debug/tools/refusal_investigation/run-router-dw.sh`. It resolves the repository from its own location, accepts a `--source` override, requires a source-private external `ROUTER_DW_CACHE`, and keeps temporary/build/output state outside the workspace. `--token-counts` selects a small explicit shape set, and `--save-token-counts` saves exact rank0 operands and first dW. Default early-pin behavior, original ten shapes, twenty repeats and three layouts remain unchanged. CPU argument parsing, shell syntax and whitespace checks passed.

### Measured result after production exited

Both startup-only tests exited0. All eight host-order ranks report classic32MiB/Lt1MiB, despite final environment strings `:16:8`/`1`; all eight early-pin-host ranks report classic128KiB/Lt1KiB. Preferred BLAS is cuBLASLt in both contexts. No effective getter is called before installation.

Each context then swept every K1…10240, two repeats, all eight GPUs, actual production dW layout `[256,K]` stride `(1,256)` × `[K,2048]` stride `(2048,1)`. Each context performed163,840 GEMMs, plus one separately profiled GEMM per rank. All327,680 swept outputs were finite and byte-identical across ranks/repeats within their context. Host-order took53.18–53.48seconds/rank; early-pin-host took53.70–54.07seconds/rank, excluding startup. No rank-local native exception or within-context fault was observed.

**Cross-context SHA256 differs at every K1292…10240 (8,949 sizes), and agrees at K1…1291.** At the separately profiled K8192, host-order selects `cutlass_80_simt_sgemm_128x64_8x5_nt_align1`; early-pin-host selects `sm80_xmma_gemm_f32f32_f32f32_f32_nt_n_tilesize32x64x8_stage3_warpsize1x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas`. This demonstrates implementation selection changes, not a claim about a particular split-K or atomic scheme.

Fresh bounded two-repeat runs saved exact rank0 operands/output at K1292 and8192 in both contexts; all ranks again agreed within each context. CPU comparison verifies operands byte-identical, finite dW, and saved output SHA equal to the respective all-K run:

| K | Different dW elements /524,288 | Maximum absolute difference | Median absolute ULP among differences | Signed ULP range, early minus host |
|---|---:|---:|---:|---:|
|1292|401,129 (76.51%)|7.62939453125e-6|2|−211,456…66,880|
|8192|471,576 (89.95%)|6.103515625e-5|3|−2,162,688…319,968|

ULP distance uses monotonic ordered IEEE754 FP32 bit keys, computed in int64; signs refer to early minus host. Minimum nonzero absolute distance is1ULP in each case. The99th percentiles among differences are68 and146ULP respectively. Large ULP counts near cancellation must not be read as large absolute errors. CPU analysis did not initialize CUDA.

Outputs and receipts are under `/mnt/local_store/refusal-work-20260919/step13-investigation/`:

- `workspace-host-startup/`, `workspace-early-startup/`: all-rank effective startup receipts.
- `workspace-host-all-k/`, `workspace-early-all-k/`: per-K per-rank hashes, summaries and profiles.
- `workspace-host-snapshots/`, `workspace-early-snapshots/`: exact operand/dW tensor files and repeated measurements.
- `workspace-context-verified-summary.json`, `workspace-context-tensor-comparison.json`: independent CPU comparison receipts.

Reproduce the full comparison in fresh processes using each `MODE` value `host-order` and `early-pin-host`:

```bash
ROUTER_DW_CACHE=/mnt/local_store/<source-private-cache> \
  bash isoexec/debug/tools/refusal_investigation/run-router-dw.sh \
  --startup "$MODE" --out /mnt/local_store/<fresh-output> \
  --token-range 1 10240 --repeats 2 --layouts production --progress-interval 256
```

For exact tensor preservation, replace the final arguments with `--token-counts 1292 8192 --save-token-counts 1292 8192 --repeats 2 --layouts production`. The host-order behavior described above applies to the pre-fix source: after startup defaults/validation are corrected, that mode is expected to use the early-pinned sizes or fail clearly. Preserve/use the pre-fix revision for historical reproduction.

All diagnostic processes exited0; `nvidia-smi` showed no compute processes before GPU ownership was returned to the parent. No production launch or runtime edit was performed by this probe. A separate mixed-context rank experiment was not run. The observed common startup defect can change training numerics versus the intended configuration, but explaining the historical rank split additionally requires evidence of unequal effective contexts or another rank-dependent input/execution difference.

### Corrected-host startup verification

After the parent added both workspace defaults to `TRAINER_ENV` and effective-size validation to the installer, a fresh eight-rank `--startup host-order --startup-only` run passed. Both variables were initially absent on every rank; the actual host now established pins before its first native self-check, and all eight effective getter pairs were131,072/1,024bytes. The job exited0 and GPUs were empty before release to the integrated tiny smoke test. Receipts are `workspace-fixed-host-startup/startup-r<N>.json`; `workspace-fixed-host-source.json` records HEAD plus SHA256 for the modified runtime and probe sources. The all-K numerical sweep was not repeated after this correction: the measured effective context matches the already-tested early-pin-host context.
