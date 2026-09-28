# Benchmark evidence

[2026-09-28](20260928/README.md) retains the final 60-row comparison, acceptance
summary and source/environment metadata. Benchmark programs remain in
[`../bench.py`](../bench.py). Qualification results and source hashes remain in
[`../qualification/20260928`](../qualification/20260928/README.md).

Intermediate dumps and duplicate tables are archived in Git at
`339231671de6279b59496129f50e0eacb6ce72d0`. This includes:

- `20260927/`: original baseline, final dispatch, test log and provenance.
- `20260927/interim-final-v2/`: earlier candidate and its provenance.
- `20260928/qwen3_5_35b_a3b.json` and `qwen3_6_27b.json`: every raw arm,
  eager/graph timing and correctness check. Raw latencies are milliseconds.
- `20260928/comparison.md`: the duplicate rounded display table.

From the repository root, inspect a raw result without writing generated state:

```bash
git show 339231671de6279b59496129f50e0eacb6ce72d0:isoexec/ops/gdn/gdn_cpr_sm90/benchmarks/20260928/qwen3_5_35b_a3b.json
```

Use the same `git show REV:path` command with the paths above to retrieve other
artifacts. The historical narrative is available at that revision's
`isoexec/ops/gdn/gdn_cpr_sm90/PERFORMANCE.md`. Recorded source hashes identify
what was measured; they do not certify the current checkout. Keep new benchmark
outputs and caches under `/mnt/local_store`, after that path is provisioned.
