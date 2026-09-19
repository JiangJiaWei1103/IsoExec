# Step-25 metadata recovery — 2026-09-19

Read-only inspection of baseline W&B run `4jb7eaem`, local run directory `/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z`. No GPU work, network access, source edits, new production trace reads, or recomputation of the flattened-difference statistics.

## Useful discriminator

The observed divergent tokens cannot come from responses whose backend stop reason was `length` or `abort`: baseline `config.json` has `generator.apply_overlong_filtering=true`, and `skyrl/train/generators/utils.py::apply_overlong_filtering` zeroes the entire loss mask whenever `stop_reason != "stop"`. The gate selects only `loss_mask > 0`. This utility's current SHA256 exactly equals the baseline source receipt (`871221c9970dd2fdd0a9a6e75046b3f355c38d8ec551f8d7295b21976d5500aa`). Batched generation initially assigns all response tokens a mask of one, then applies this filter. `zero_variance_filter=false` and dynamic sampling is disabled.

Thus the six previously inferred divergent sequences were reported as normally stopped, conditional on correct backend stop-reason metadata. This rules out their being ordinary length-truncated responses; it does not rule out preemption, state corruption, or a mislabeled stop reason.

The local W&B event file retains the failed step's partial metrics: 2,048 responses, mean response length 3,155.05859375, minimum 207, maximum 8,192, standard deviation 2,635.30201873812. The mean implies 6,461,560 generated response tokens. Subtracting the already-known 4,020,344 audited tokens leaves 2,441,216 = 298 × 8,192. This is consistent with 298 capped responses being excluded; it is not independent proof of their individual lengths or identities.

## Timing and lifecycle evidence retained

- `run.log`: generation began 2026-09-19 03:19:34.839 UTC and ended 03:29:17.131 (582.29 seconds). Conversion reports 2,048 sequences, padded length 8,494, and no added sequence padding. Scoring began 03:29:27.385; refusal was logged at 03:31:08.913.
- Router log: exactly 2,048 routing dispatches between 03:19:35 and 03:26:56; 128 distinct prompt-affinity hashes, each repeated 16 times. These are arrival/routing events, not completion timestamps. No request IDs, response lengths, completion reasons, or batch-index joins are recorded there.
- Infrastructure log: 53 aggregate vLLM metric samples in the generation window. Maximum observed running requests 510, waiting requests 94, GPU KV cache usage 49.3%. Neither `run.log` nor the infrastructure log contains a preemption message anywhere. This weakens sustained KV-capacity pressure as an explanation but does not prove zero preemption between samples, nor constrain GDN state-slot reuse.
- The printed step-25 example is only batch response zero, answering the even-digit-sum problem. It cannot be one of the observed divergences: its contribution is at most 8,192 masked tokens, whereas the known first differing flat position is 115,506. No useful identity for the six sequences follows from this example.

## Recovery limit

`trainer.dump_data_batch=false`, `num_logger_train_samples=-1`, and `num_logger_eval_samples=-1`; unchanged `trajectory_logging.py` confirms nonpositive sample counts disable tables. Checkpoint and export directories are empty. The W&B file (22,993,213 bytes) was decoded locally: 26 history records, 5,276 system-stat records, console output, and two file references (requirements and the error traceback table). There is no hidden trajectory table, per-response length vector, UID list, token/mask batch, or scheduler/preemption trace in those records or run artifacts.

Consequently the six sequences cannot be joined to specific prompts, exact response lengths, completion times, or preemption events from the retained artifacts. The router hashes recover prompt-affinity grouping and dispatch times, but absent per-sequence mask lengths and request-to-batch mapping prevent a join from compacted flat positions. No additional search of the new production trace is relevant to this old-run limitation.
