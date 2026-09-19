# Packed router GEMM shape coverage correction

The initial source/log review below identified a coverage gap; completed GPU follow-up is recorded afterward. The earlier all-K probe's description as covering the entire production token-count range was incorrect. It covered K1–10240; production's router gradient GEMM reduces over total packed tokens, often around20000, with an additional padding allowance.

## Exact source path

All relative source references below are under `/home/ray/default/`.

- Historical `config.json` at `/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/`: lines410–417 set policy minibatch32, micro train batch1, max tokens20480, remove-microbatch-padding true; line487 sets16 samples/prompt; lines98–102 give TP4/PP1/CP1/EP8; FP8 is disabled (line133).
- `SkyRL/skyrl/backends/skyrl_train/workers/worker_utils.py:441–455`: positive max_tokens selects TokenBasedBatchIterator; sample-count micro_batch_size is ignored. Lines270–277 count attention-mask tokens and balanced-pack into20480-token bins. `SkyRL/skyrl/train/dataset/bin_packing.py:196–219` admits another sequence only when summed real tokens fit; oversized single sequences are an explicit soft-cap exception. Under the configured generation maximum10240, that exception is not expected.
- `SkyRL/skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py:1387–1394,1460–1467`: token-based batches are then padded to the largest row count within that DP worker's accumulation window. Lines989–997 give each added dummy row one valid token. Entire dummy microbatches initially have one valid token too (`worker_utils.py:297–312`).
- `SkyRL/skyrl/backends/skyrl_train/distributed/megatron/packing_utils.py:22–34`: TP4/CP1/noFP8 gives alignment4. `megatron_utils.py:489–501,513–517` rounds every row's valid length independently to4 and sets packed token dimension to the sum (CP1). `megatron_model_wrapper.py:404–419` passes this packed sequence to the model.
- `IsoExec/isoexec/runtimes/megatron/host.py:449–474` accepts `[1,T]`, reads T from input width and verifies the padded cumulative lengths sum to T. The batch dimension1 is the final packed carrier, not one original sample. `IsoExec/isoexec/runtimes/eager/host.py:424–432` evaluates router scores with `[T,2048] @ [2048,256]`; native weight gradient is `[256,T] @ [T,2048]`. Per-document boundaries affect attention/positions but do not split this GEMM.

For a real bin with b rows of lengths L_i, and B=max real-bin row count in its DP accumulation window:

`T = sum_i 4*ceil(L_i/4) + 4*(B-b)`.

This includes sequence-alignment padding and the single-valid-token dummy rows. Since sum L_i≤20480, a conservative bound is `T≤20480+4B`. The configured per-DP minibatch has32×16/2=256 samples (`SkyRL/skyrl/train/utils/utils.py:113–115`), so **21504 is a conservative bound**, not a claim of the tight maximum or observed maximum. T is a multiple of4. This bound assumes ordinary fixed16-response minibatches and sequences no longer than the configured engine limit.

Padding can really exceed20480: with input lengths `[10240,10240]` plus254 one-token sequences, the balanced packer produces bins with2 and254 rows. Padding the first to254 rows gives `T=20480+252*4=21488`. This is an allowed source-level geometry example, not a recovered production batch or a numerical experiment.

## Surviving historical evidence

`/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/logs/infra-260919_102902.log:53644` reports DP1,60 microbatches,1,205,396 tokens at16:44:36 before the step13 source refusal. Mean pre-alignment tokens are20089.933 per microbatch. Line53645 reports DP0 mean19432.817. Subsequent DP1 windows at lines53680,53692,53704 average20181.015,20130.627,20005.889 respectively.

The log's `seq_len=8626` is the original padded row width, not T: worker lines1476–1482 derive tokens from the sum of microbatch attention masks, after dummy-row padding but before alignment padding. Actual mean T is at least the logged quotient. Thus some historical router GEMMs unquestionably exceeded16384 and10240. These aggregate logs cannot reconstruct each exact T, bin membership, or the first faulty shape.

Independent extracted metadata is `packed-router-shape-evidence.json` alongside this report. Across96 logged DP windows, maximum mean pre-alignment token count is20319.358.

## Actual previous probe coverage

- Initial sampled native dW probe: K in1,17,128,511,1024,2048,4096,8192,10240,16384; twenty repeats and three layouts. The saved `/mnt/local_store/refusal-work-20260919/router-dw-probe/rank0.json` verifies this set. Therefore K16384 was tested, but no shape near20000 or padding-above20480 was covered there.
- Original all-K and both host-workspace-context all-K sweeps: exhaustive K1–10240 only.
- Full35B backward probe: maximum total T10240 (long values10226,10229,10237,10240), two microbatches, one update.
- Actual single-MoE backward probe: base maximum8192 plus at most17 DP/micro offsets; checkpoint variant similarly short.
- Controlled native optimizer tests exercised full router parameter/buffer geometry using supplied gradients, not router GEMMs of production packed T.

The `router-dw-all-k-report.md` title and interpretation were corrected after the failed production run released its GPUs. The source review identified an untested native GEMM shape range; it did not establish a nondeterministic shape or the historical rank2/6 cause. The follow-up below subsequently tested that range.


## Completed expanded native dW sweeps

Both immutable-source contexts passed every K=10241–21504, inclusive, with production layout and two repeats on all eight GPUs. Each context covers 11,264 cases and 22,528 compared outputs per rank; combined, this is **360,448 outputs with zero direct cross-rank/repeat differences and zero nonfinite values**. Both jobs exited 0, final coverage validators passed, and GPUs were released.

| Context | Source commit | Startup | Effective cuBLAS / cuBLASLt workspace, verified on all eight ranks |
|---|---|---|---|
| Historical | `dfc0a2e1bab29b7ce4fba8ce28a326b9a947a81d` | `host-order` | 32 MiB / 1 MiB |
| Fixed workspace | `8f5b8300e08caa277d55d242ee2b80aa4032bef1` | `early-pin-host` | 128 KiB / 1 KiB |

The current probe/launcher ran against these archived sources through `--source`, with separate fresh source-private caches. The historical archive is necessary: today's fixed host would not recreate the old cached workspace state merely by selecting `host-order`. The fixed archive excludes the then-in-progress norm correction. Source/archive/tool SHA-256 receipts and exact commands are retained externally.

Within each context, the probe compares every FP32 output's integer bit pattern against rank0 and its own first repeat; these are direct comparisons, not custom fingerprints. Rank0 sweep-body times were 64.00 seconds historical and 68.19 seconds fixed. The first-output raw-byte SHA-256 differs between contexts at all 11,264 K values, while each context is internally consistent. Full cross-context output tensors were not saved, so the sweep does not quantify those differences or identify which context caused the historical router divergence.

Together with the earlier K1–10240 sweeps, this closes the **enumerated K coverage gap up to the conservative configured bound**, not the full-model execution-history gap. Inputs remain synthetic; packing determines this GEMM's K but the probe does not recreate historical backward operands, accumulation, Adam state or stream history. No historical router replica divergence was reproduced.

Evidence: `/mnt/local_store/refusal-work-20260919/router-dw-expanded/report.md`, `prepared.json`, `{historical,fixed}-verified.json`, `cross-context.json`, and the two complete output directories and logs. All artifacts remain external.

## Separate normalization defect and remaining validation

Production `xzs2m2p4` passed its first logprob gate but refused before optimizer update1 because the 81 complete replicated normalization gradients disagreed. Saved FP32 tensor values and a direct GPU reproducer establish an unordered atomic weight-gradient reduction defect. Commit `dc9f753` replaces atomic accumulation with disjoint block partials followed by a fixed-order FP32 reduction, without adding TP averaging or relaxing comparisons. The correction passes direct replica/repeat controls and 69 GPU plus 8 CPU tests; see [the defect/fix report](norm-backward-replica-fix.md).

That confirmed norm defect is separate from this router shape-coverage result. Its relationship to historical step13 router-weight divergence remains unproven. Full-model validation at 20,480 and 21,504 packed tokens passed on all eight ranks, capturing all complete replicated gradients including norms and completing native CPU Adam. See [full-model validation](full-model-backward-report.md). **Fifty successful production steps remain outstanding.**
