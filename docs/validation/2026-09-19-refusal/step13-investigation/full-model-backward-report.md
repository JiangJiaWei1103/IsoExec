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
