# What the source-replica check can establish

The retained step-13 intersection table contains 256,364 fragments. Counting the source ranks that own each fragment gives:

| Source copies | Fragments | Rank pattern |
|---|---:|---|
| 1 | 251,904 | 31,488 unique-owner fragments per rank |
| 2 | 4,240 | 1,060 per DP pair: [0,4], [1,5], [2,6], [3,7] |
| 8 | 220 | Every rank |

Only the 220 eight-copy fragments provide comparisons across TP peers. They include the 40 main-model router weights, normalization weights, shared-expert gates, and nine MTP fragments. These counts describe captured source coverage; the new update checks additionally require trainable parameter metadata.

The observed router1 disagreement is the **only detected source-replica inconsistency**, not proof that every other parameter update was numerically correct. Unique-owner expert fragments have no independent source copy. The two-copy DP fragments normally receive the same owner-computed parameter through the distributed optimizer's all-gather; agreement proves consistency of those copies, not correctness of the update they share. Even eight agreeing copies may share the same numerical error.

Consequently, the rank2/6 versus other-ranks split strongly identifies a trainer consistency defect, but does not establish that its initiating fault affected only one operation or one tensor. New update-boundary checks can distinguish complete-gradient divergence, finalization/state divergence and post-update divergence for declared trainable TP replicas. They cannot certify unrelated unique-owner computation.

Evidence: `/mnt/local_store/refusal-work-20260919/step13-investigation/replica-coverage.json`, computed without Torch or CUDA from `/mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/.trainer/rank0-pid1100474/step13/provenance-table.json`. All eight historical table files were previously verified identical. The calculation counts each fragment ID's appearances in `table["source"][rank]`; it does not infer ownership from tensor names.
