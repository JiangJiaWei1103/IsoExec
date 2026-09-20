# CPUAdam advancement ledger

This read-only observer retains optimizer advancement metadata across clean receipt rotation. Run it alongside `watch_production.py`, using a separate external output file:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python \
  isoexec/debug/tools/refusal_investigation/advancement_ledger.py \
  --run /mnt/local_store/isoexec-sm90-prod/RUN \
  --artifact-root /mnt/local_store/isoexec-refusals/RUN \
  --output /mnt/local_store/monitor-RUN/advancement.json \
  --ranks 8 --updates 200 --steps 50 --interval 12
```

`--once` performs one poll. The loop also stops after reading the run's terminal `exit.json`; it never stops training. Arguments must be positive, and an existing ledger's run, artifact root, rank count, update count, and training-step count cannot change. Earlier temporary ledgers lacking these identity fields require a new output file.

The supported scope is the pinned 35B production HDO CPUAdam configuration. Every rank must own at least one trainable TP-replicated parameter. Each owned row must report `advanced`, an Adam step state, and a current CPU-input-gradient hash. The ledger stores these fields and finite scalar counter ranges when actually available, never tensors or full hash vectors. Tensor-valued counters have no readable numeric value in the receipts. `not-advanced` means an unverified or possibly skipped update requiring investigation; ordinary GPU Adam can lack the counter used by this diagnostic, so this ledger must not certify that provider.

Receipt reads are accepted only when device, inode, modification time, and size agree before and after reading. Unchanged receipts use the cache; incomplete or changing files retry on the next poll. Summaries and observed anomalies survive receipt rotation. Missing future updates remain pending. Grad-norm checks require finite logged policy norms for every expected training step, including the last; those values aggregate mini-batches and do not expose individual update norms.

`advancement_complete` requires all expected rank/update receipts with valid advancement evidence. `evidence_complete` additionally requires all finite training-step norms. Neither is a production-success verdict: terminal success, exact logprob gates, engine and trainer checks, and all three optimizer boundaries must also pass their existing monitors. Only declared TP-replicated parameters are covered here; this does not independently certify every sharded parameter's update.

CPU-only retention, read-race, skipped-update, and coverage fixtures:

```bash
TMPDIR=/mnt/local_store/tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  python isoexec/debug/tools/refusal_investigation/test_advancement_ledger.py
```
