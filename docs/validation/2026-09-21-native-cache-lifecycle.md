# Native cache and warmup lifecycle

Source audit, 2026-09-21; no GPU execution or runtime edits. Native systems avoid repeating cold work by retaining live workers, reusing compiled kernels and chosen tactics, and replaying captured graphs. They also move some cold work into startup. These are distinct mechanisms: a faster second step does not establish that the first step's cost was all compilation, nor that a new process will be equally warm.

## Inspected versions and scope

`V/` below is the **installed vLLM wheel** at `/mnt/local_store/isoexec-build-clean/envs/core/lib/python3.12/site-packages/vllm`, used by the completed comparison. Its package metadata is `1.0.0.dev20260620+cu130`, with module version `0.22.1rc1.dev436+g6f573f486`. The separate `/home/ray/default/vllm` checkout is newer (`01466b4c7154ec68ab2f964a50346c6eae260b7f`) and is not the source used for the vLLM findings below.

`T/` is `/mnt/local_store/isoexec-build-clean/envs/core/lib/python3.12/site-packages/triton`. `S/` is the installed editable SGLang source at `/home/ray/default/sglang/python/sglang`, checkout `0f18d389b46bdb8d8860481019f55b402ec65a06`. SGLang findings describe local implementation mechanisms, not a measured SGLang training run.

Both completed comparison arms explicitly used vLLM compilation mode 0 and `FULL_DECODE_ONLY` CUDA graphs. Consequently vLLM's model-level `torch.compile` cache is an available native mechanism, **not an explanation proven active in these two runs**. Low-level JIT kernels and CUDA graph capture are separate from model compilation.

## What the completed run actually shows

| Arm / step | Generated tokens | Generation s | Scoring s | Policy update s | Weight sync s | Whole step s | Step s / million generated tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 1 | 488,054 | 35.55 | 64.16 | 123.96 | 5.58 | 256.98 | 526.55 |
| Native 2 | 453,407 | 26.80 | 10.27 | 34.92 | 5.39 | 77.64 | 171.23 |
| IsoExec 1 | 492,324 | 57.36 | 261.70 | 220.90 | 7.63 | 575.06 | 1168.04 |
| IsoExec 2 | 455,547 | 23.37 | 5.66 | 21.87 | 6.49 | 57.66 | 126.58 |

Native also has a large first-step cost. Step 2 generates about 7–8% fewer tokens, but normalized step time falls about 67% native and 89% IsoExec. Native first-step logs contain JIT-monitor, TorchDynamo and TileLang compilation messages; IsoExec first-scoring receipts show repeated PIK tuning for distinct exact lengths. These support first-use work as a contributor, not exclusive attribution of every second.

Startup is outside those step timers. The manifest-to-near-loop-start intervals were 1877 s native and 865 s IsoExec; manifest-to-successful-exit intervals were 2447 s and 1708 s. These include uninstrumented setup and must not be labeled pure compilation time. Native and IsoExec both captured 39 decode graphs before the loop; their reported capture intervals were approximately 5 s and 275 s, respectively, without an isolated split between graph recording and preparation/tuning. Thus timed-five-step and full-cold-job comparisons answer different questions.

Direct phase sources are `/mnt/local_store/isoexec-verl-9b-compare-20260920/{native,isoexec}/metrics.jsonl`. Timestamp/log provenance and attribution limits are recorded in `/mnt/local_store/isoexec-tuning-20260921/cold-phase-audit/audit.{json,md}`. Lazy optimizer allocation and trainer compiled helpers are source-proven additional mechanisms, but no isolated allocation timer was recorded. The first-step residual outside named subphase timers is also unassigned.

## Within a run versus across launches

| State | Later steps in the same workers | Fresh workers / launch | Evidence |
|---|---|---|---|
| Triton compiled kernel | Reuses loaded specialization | Can load matching compiled artifacts from disk | `T/compiler/compiler.py:245–270`; `T/runtime/cache.py:315–317` |
| Triton autotune winner | Reuses `Autotuner.cache` for an existing key | Reuses disk timings only when `cache_results` or its global knob is enabled; otherwise retunes | `T/runtime/autotuner.py:37–39,173–242` |
| vLLM CUDA graph | Replays the graph stored for its batch descriptor | Recaptures against the new process's buffers; the inspected path does not serialize live graphs to disk | `V/compilation/cuda_graph.py:207,230–263,360`; `V/v1/worker/gpu_model_runner.py:6520–6631` |
| vLLM compiled model artifacts | Reuses in-process compiled functions and range dispatch | Loads compatible rank/prefix-specific disk artifacts when compile caching is enabled | `V/compilation/backends.py:164–232,1026–1083` |
| vLLM FlashInfer tactics | Warmup populates process-local autotuner state | This installed version disables its persistent-file path because of known key collisions | `V/model_executor/warmup/kernel_warmup.py:109–142` |
| SGLang warmup/tactics | `_kernel_warmed_up` prevents repeated model-runner warmup | Eligible FlashInfer paths can load version/architecture/model/topology-qualified JSON files; defaults permit reuse | `S/srt/model_executor/runner/base_runner.py:234–261`; `runner/flashinfer_autotune.py:137–174,249–288`; `S/srt/environ.py:993` |
| SGLang decode graph | Pads to captured buckets and replays live graph artifacts | Rebuilds runner buffers and captures configured shapes | `S/srt/model_executor/runner/decode_cuda_graph_runner.py:1029–1104,1328–1350,1479` |
| Adam optimizer state | Reuses state attached to parameters | A fresh optimizer without restored state initializes it again | Installed Torch `torch/optim/adam.py:162–189` |

Changing weight **values** does not by itself require recompiling a kernel whose input signatures, constants, layout and code remain the same. Graph replay additionally requires valid captured addresses/resources. These execution caches must not be confused with KV/recurrent/prefix contents, which depend on the current model and sequence and have separate invalidation requirements.

## vLLM: front-load bounded work and retain live artifacts

`V/v1/worker/gpu_worker.py:592–630` selects compile sizes not already covered by graph captures, ensures compile ranges receive a representative size, runs dummy forwards, performs kernel warmup, then captures graphs. The compile-size work is conditional on model compilation mode. Kernel warmup/capture has its own conditions.

`V/v1/worker/gpu_model_runner.py:6520–6631` captures larger shapes first to reuse graph-pool memory, executes configured eager warmup iterations before each capture, disallows unexpected capture after startup, and locks maximum workspace capacity after profiling. Graph keys are `BatchDescriptor(num_tokens, num_reqs, uniform, has_lora, num_active_loras)` (`V/forward_context.py:29–54`), held in a per-wrapper dictionary. `clear_graphs()` clears that dictionary; ordinary replay uses the captured graph. This is process-local execution state, not a persistent cache of model outputs.

The installed GDN layer prewarms its chunk kernels during profiling, before KV allocation, because real inference might otherwise autotune after memory has been reserved (`V/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1068` onward). A fixed chunk size means one representative sequence length covers those kernel geometries. That is a useful structural warmup pattern, not a universal guarantee that one arbitrary dummy batch warms every operator.

Native FLA also makes reuse explicit in its kernel keys: `/home/ray/default/flash-linear-attention/fla/ops/gated_delta_rule/chunk_fwd.py:30–39` tunes on `H, HV, K, BC` and excludes sequence length `T` from JIT specialization; `fla/modules/l2norm.py:78–84` tunes on `D, NB`. These are concrete examples of sharing choices across varying sequence lengths through stable operator geometry, rather than attaching a fresh decision to every observed length.

## Cache identity, persistence and concurrency

**Triton separates compiled code from timing decisions.** The compiled-artifact key includes the Triton implementation key, source hash, backend hash, backend-options hash and cache-invalidating environment (`T/runtime/cache.py:315–317`). `T/compiler/compiler.py:245–270` loads a matching artifact group instead of compiling again. This does not automatically preserve which candidate was fastest.

The autotuner's process-local key is the decorator's named key arguments plus tensor dtypes (`T/runtime/autotuner.py:215–223`). Its optional disk key also includes the Triton implementation key, backend target hash, JIT-function cache key, invalidating environment, tuning key and the **pruned candidate configurations** (`:173–190`). Saved timings select the winning configuration on reload (`:193–208`). Therefore a source/backend/configuration change can invalidate timing reuse, and persistence is opt-in by default (`:381–438`). Callers still have to include every semantic selector in their tuning key; Triton cannot infer a missing operator flag.

**Persistence was active in the actual comparison.** Installed `V/env_override.py:106–113` defaults `TRITON_CACHE_AUTOTUNING=1` unless explicitly overridden. FLA independently defaults `FLA_CACHE_RESULTS=1` and passes `cache_results` when the installed Triton supports it (`/home/ray/default/flash-linear-attention/fla/utils/_config.py:11`, `_compat.py:21–22`). The saved run directories contain 17 native and 742 IsoExec upstream `*.autotune.json` files. Thus the separate IsoExec PIK JSON cache's exit-time save does **not** mean tuning decisions lacked prompt disk persistence: upstream Triton already saved individual results during execution. The comparison launcher deliberately used distinct per-arm cache directories (`examples/validation/run_verl_qwen35_compare.py:140–143`), so neither arm inherited the other's warm cache.

There is a distinction to resolve in the shared PIK code when canonicalizing shapes: its dictionary wrapper canonicalizes M for the in-memory lookup and its own JSON export, while upstream `Autotuner.run` constructs the exact argument key and passes that original key into `check_disk_cache`. Canonicalizing only the dictionary does not canonicalize upstream's disk namespace. A fresh process encountering a different first length in an equivalent bucket may therefore miss upstream's exact-M disk entry even though the execution plan can safely be shared. This is visible in `T/runtime/autotuner.py:215–242` and IsoExec `isoexec/ops/collectives/pik/autotune_cache.py:_BucketedCache`. Correct shared geometry must align lookup/persistence identity without changing the real M used by kernel launches. Exact-M printed or disk keys alone do not prove that the process-local dictionary lacked bucketing.

Triton's file writer uses a PID/UUID temporary directory followed by atomic `os.replace` (`T/runtime/cache.py:102–126`). Readers do not see a partially written file. This does **not** serialize concurrent cache misses: the inspected autotune path can let multiple processes benchmark the same absent entry. Atomic publication and single-flight tuning are separate properties.

vLLM's model-compile cache namespace combines environment, resolved configuration, traced-source contents and compiler hashes, then adds `rank_<rank>_<dp_rank>/<prefix>` (`V/compilation/backends.py:1026–1083`). The inner lookup includes compile range, graph index and compiler name (`:164–232`). Compiler factors include system state, Torch implementation key and portable Inductor/Functorch configuration (`V/compilation/compiler_interface.py:170–190`). Inductor and Triton caches are redirected into the associated cache subtree (`:463–480`). The top-level cache-index writer at `V/compilation/backends.py:215–221` writes directly; this source audit does not establish safe concurrent independent jobs sharing that same index. Rank partitioning alone is not an inter-job lock.

**A concrete warning against incomplete persistence:** `V/model_executor/warmup/kernel_warmup.py:109–112` sets `_FLASHINFER_USE_PERSISTENT_CACHE=False`, documenting collisions such as `use_8x4_sf_layout=True/False` choosing invalid tactics. The active branch performs dummy-forward autotuning in each process then a world barrier (`:129–142`). A rank-zero tune, broadcast and file-loading branch exists (`:144–190`) but is disabled in this installed version. Its apparent design must not be reported as active behavior or copied without resolving key completeness.

## SGLang: versioned tuning and cross-rank agreement

The shared runner's `_kernel_warmed_up` guard performs communication-workspace preparation and eligible autotuning once per model runner (`S/srt/model_executor/runner/base_runner.py:234–261`). Decode capture calls it before sweeping capture buckets; configured buckets are bounded by request capacity and alignment (`runner/base_cuda_graph_runner.py:64–101`). Replay pads to the next captured bucket (`runner/decode_cuda_graph_runner.py:1328–1350`), rather than creating one graph for every observed batch size.

FlashInfer cache paths include FlashInfer version and SM architecture, then a hash of model path, dtype, quantization, selected backend, TP/PP/attention-DP/MoE-EP sizes, HF configuration class, skip policy and draft quantization where applicable. Files are partitioned by TP/PP/DP rank (`runner/flashinfer_autotune.py:137–174`). FlashInfer also checks its own environment metadata when loading.

Before synchronized tuning, SGLang gathers hashes of the rank-local cache contents **and load environment**. If they differ, it discards the disagreeing cache state so all ranks enter the same profiling sequence. It sets a TP CPU process group for FlashInfer timing reductions, so timing noise does not independently choose different tactics on each rank (`:177–288`). This is useful distributed coordination; these inspected paths do not establish a general inter-job file lock.

Two limits are explicit. Deterministic-inference mode skips this autotuning because shape-specific tactics can change reduction order (`:54–65`). Also, decode warmup need not cover larger prefill shapes: an optional EXTEND warmup exists for that gap (`:331` onward), and `SGLANG_FLASHINFER_AUTOTUNE_EXTEND` defaults to false (`S/srt/environ.py:997`). The file-cache switch defaults to true (`:993`), subject to the eligibility gate for supported model/backend paths; this is not universal autotuning for every SGLang model.

## Implications for IsoExec

The useful shared-operator pattern is **bounded geometry, complete versioned keys, persistent code/timing artifacts, and explicit warmup before critical execution**. Upstream Triton's per-key timing cache supplies source/backend/configuration identity and atomic publication; it does not supply IsoExec's cross-site arithmetic admission, geometry policy, or single-flight cross-rank tuning automatically.

The bounded next change is to align canonical-M memory and upstream disk keys, enable compatible persistence explicitly at the shared operator rather than relying on a vLLM import side effect, and use deliberately shared compatible cache paths when measuring warm launches. Upstream already provides prompt per-key saves. Preserve the outer schedule picker's live numerical admission; persisted timing is not a replacement for arithmetic qualification. This does not require a broad backend rewrite.

For exact sampled-token logprob equality, tuning must select only implementations that preserve the declared arithmetic across trainer, prefill, chunked prefill, decode and supported parallel layouts. Matching tactics between ranks is insufficient if the trainer and engine still evaluate different reductions. New configuration flags, precision plans and layout semantics must be represented in cache identity or proven irrelevant.

Measure startup, first trainer score, first backward/optimizer update, first rollout and later steps separately. Report true cold-launch cost and reused-process/reused-disk cost separately. Warming merely moves work unless persistence or fewer equivalent tuning cases actually removes it. Keep any new persistent artifacts outside the source workspace, and do not persist sequence-dependent model state as though it were an execution plan.

The decisive next validation is a fresh-process cache test: process A tunes M=65; process B first sees M=99 in the same bucket and performs zero candidate benchmarks, with exact M preserved at launch and bitwise-equal outputs. Separately test compatibility invalidation, concurrent publication, malformed records, and CUDA graph replay. Then compare cold-cache and reused-cache launches with identical configuration, recording startup separately. Single-process cache tests cannot establish this result.

## Official documentation cross-check

[Triton's autotune API](https://triton-lang.org/main/python-api/generated/triton.autotune.html) documents named tuning keys and optional disk timing persistence. [PyTorch's compile-caching tutorial](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html) separately describes compiled artifacts, autotuning results, and export/import of compiler caches. These corroborate the distinction between compiling a candidate and remembering the winner; the installed source and saved run artifacts above establish which mechanisms were active here.
