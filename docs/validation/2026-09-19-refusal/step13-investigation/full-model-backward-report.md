# Live full-model backward validation

Source: `/home/ray/default/IsoExec`, clean commit `765cb11` on `fix/refusal-replay-router`. No tracked source changed while either test ran. Both invocations use distinct live-source private cache `full-backward-live-cache`; the failed snapshot and its cache were not modified.

Both tests passed on all eight ranks using the actual 35B model checkpoint, TP4/DP2/EP8/ETP1, native Megatron DDP, production checkpoint settings, FP32 routers, and precision-aware CPU-offloaded fused AdamW. Input tokens come from recorded production step12 requests. Each test accumulates two teacher-forced microbatches then performs one real optimizer update.

| Test | Token lengths (DP0; DP1) | Runtime | Peak PyTorch allocated/rank | Outcome |
|---|---|---|---|---|
| Short | 128,131; 139,142 | 378.4s including private extension rebuild | 33.82 GiB | all8 clean |
| Long, pinned CPU snapshots | 10226,10229; 10237,10240 | 446.9s | 35.83 GiB | all8 clean |

Physical GPU memory was higher than PyTorch allocated accounting: observed about41GiB short and up to58GiB long. Host memory remained sufficient throughout (over1TiB available during long snapshots).

For **each microbatch on each rank**, all1,160 captured boundaries were finite and bitwise equal within the applicable four-rank tensor-parallel group. This covers all40 layers' replicated hidden states, original/recompute activation agreement, full router dprobs/dlogits/raw dW and DDP accumulation before/after. Every layer ran exactly twice (original plus recompute). Each run emitted exactly eight checkpoint re-entry FIRED messages, and recorded zero native mm/BMM/addmm calls inside layer forwards and zero native exceptions.

Native gradient finalization and the actual CPU optimizer update passed. All40 post-update router weights were compared within each TP group. Focal router1 optimizer-owner gradients, parameters, CPU moments/step, and GPU update boundaries also passed. This checks owner6 versus owners4/5/7, the observed production fault pattern; it is not a claim of an independent global cross-DP model-weight comparison.

Limits: this uses the base pretrained checkpoint because historical evolved step12 weights/moments were not saved. Teacher-forced NLL includes prompt tokens and is not the production PPO loss/mask. Two microbatches and one update per invocation do not recreate twelve production steps of optimizer history. Snapshot hooks add copies; comparisons synchronize after the full microbatch backward, and long snapshots transfer to pinned host memory. Clean results therefore do not establish the original divergence's cause or prove the checkpoint-alias fix caused its disappearance.

Durable evidence: `full-backward-live-{short,long}/rank*/{setup,micro0-before-dp,micro1-before-dp,after-dp,after-optimizer,summary}.json`; each output also has the exact harness snapshot and `verified-summary.json`. Logs are adjacent `.log` files. External verifier `verify-full-model-probe.py` asserts all8 clean, exactly2 calls/layer, zero nonfinite/mismatch/native-forward/exception records, all required capture counts and eight TLS FIRED messages.


## Expanded validation after the normalization fix

Runtime fix `dc9f753`, clean frozen HEAD `81ac5fc`, same actual 35B checkpoint and TP4/DP2/EP8/ETP1 mesh. The fresh private cache was `norm-dw-fix/full-model-large-build`; neither earlier cache was modified. Both DP replicas used exact packed totals 20,480 and 21,504 for the two accumulated microbatches. All eight ranks passed and the process exited 0; root independently confirmed an empty GPU process list afterward.

Each microbatch now checks **1,523 captures per rank**, including incoming, before-add and after-add gradients for all 161 complete replicated parameters: 81 ordinary norms, 40 routers and 40 shared-expert gates. All 322 parameter hook events per rank fired exactly once as required. Cross-TP bytes, original/recompute bytes, finite checks and native exception records were clean. This closes the earlier probe's omission of norm parameter gradients.

After native finalization, only valid optimizer-owned intervals are compared: 106 owned replicas on ranks 0–3 and 105 on ranks 4–7, with 25 declared TP partials each. Ranks 4–7 additionally retain the focal router's full gradient. All finalized comparisons passed. The actual CPU Adam step succeeded with gradient norm **7.0115556716918945**. Post-update captures (147 on ranks 0–3, 156 on ranks 4–7) compare all 40 router model weights, focal router state/transfer boundaries and retained finalized gradients. They do not independently compare all 81 norm model weights after the update; production boundary diagnostics provide that coverage.

Harness completion took 1,266.6 seconds including cold builds and large pinned-CPU snapshot comparisons. Peak rank0 PyTorch GPU allocation was 49,534,505,984 bytes. Process cleanup took additional time and completed normally. The earlier limitations still apply: base-checkpoint NLL, two microbatches, one update, and synchronization introduced by capture are not evolved production PPO history or the required 50-step run.

Evidence: `/mnt/local_store/refusal-work-20260919/norm-dw-fix/full-model-large/`, adjacent `.log`, `full-model-large-source.json`, and `full-model-large-verified-summary.{json,md}`. Root independently checked all eight ranks at all four comparison stages, process exit 0 and GPU release.
