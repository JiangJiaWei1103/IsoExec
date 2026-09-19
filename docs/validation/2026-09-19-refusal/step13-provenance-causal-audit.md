# Step-13 trainer source-replica provenance refusal

Run `avoueh70` refused before step-13 generation. This read-only audit decoded all eight ranks' retained step-12/13 source manifests, oracle manifests, intersection tables and resident sync/scoring hashes. Detailed output: `step13-provenance-decoded.json`; reproducible decoder: `decode-step13-provenance.py` in this directory.

## Established evidence

- Step 12: no disagreements across any overlapping source fragment. The router in question has identical hashes across all eight ranks at both sync and pre-scoring capture; scoring verdicts are clean.
- Step 13: exactly one conflicting source fragment among the full captured source manifests: fragment **12527**, `lm.layers.1.mlp.router.weight`, dimension 0, range **[0,256)**. Every source rank maps this full fragment at local offset zero. The actual tensor is **FP32 [256,2048], 2,097,152 bytes**, replicated on all eight ranks.
- Actual step-13 groups are **ranks 2/6** versus **ranks 0/1/3/4/5/7**. Source fingerprints: 2/6 `2c47a58c26ae6e9b034fa52a92a7aa2ea2e5a3c4b7e3e91d39188dec0457a22b`; others `bc50c747bf9f826452ef4387d175d265c8849d63b3d2728140fda67283b05734`.
- The reported mismatch ranks 2,3,6,7 are **transitions between adjacent observed replica values**, because `prepare()` overwrites its expected value after every rank. Ranks 3/7 return to the majority value; the report is not an attribution that they are corrupted. Neither hash group is established as numerically correct merely by majority.
- The independent earlier `sync.json` resident hash capture gives exactly the same two groups. On every rank, `SHA256(bytes.fromhex(sync.logical_hashes[name].sha256))` equals the later binary source fingerprint. This is two separately executed resident reads agreeing under the same deterministic hash implementation, not two different hash algorithms.
- Cross-group sync hashes differ in **30 of 32 64-KiB chunks**. The two matching chunks are indices **17** (byte interval [1,114,112,1,179,648), expert rows [136,144)) and **20** ([1,310,720,1,376,256), rows [160,168)). Each chunk spans eight complete expert rows of 2,048 FP32 elements. Every other chunk differs. Detailed ranges and both fingerprint lanes are saved in the JSON. This is not localized to one tensor element or one chunk; actual element counts and ULPs are unavailable.
- All eight saved table files agree, all eight oracle files agree, and every source payload has the exact expected fragment-ID coverage. No coverage error or alternate layout explains this comparison.

## Verifier semantics and false-positive review

Active source: `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/refusal/provenance.py`.

`IntersectionPlan` computes logical range intersections from source/destination layout declarations. This router is unsharded, so its one fragment covers the complete matrix with identical dtype/shape/range on every rank. `views()` uses detached `narrow(0,0,256)`; this introduces neither a different shard offset nor a numerical conversion. At 2 MiB it is below the 256 MiB scratch threshold and is not recursively tiled. `fingerprints()` hashes the one tensor-hash digest once. The independent sync-hash derivation confirms the exact fragment hash calculation for every captured rank.

`hash_tensors()` holds contiguous tensor references through its descriptor kernel and host readback. The kernel's integer reductions are deterministic modulo 64 bits; floating-point reduction order is not involved. The outer SHA256 hashes shape/dtype/chunk fingerprints, not raw parameter bytes. A differing deterministic fingerprint establishes differing captured byte input under the hash implementation; identical fingerprints are not a mathematical proof of identical raw bytes. A hash-kernel/runtime fault is not logically impossible, but the same split across repeated reads, two DP-related ranks, and 30 chunks is materially stronger evidence than a lone mismatched hash.

The replica comparison is semantically appropriate: the model holds MoE router weights FP32 and replicated, and its declarations/name-to-HF mapping identify the full matrix. The artifact tables show no TP split for this tensor. A legitimate different shard is not being compared as a replica.

The CPU-store exchange returns every peer's current recorded payload, and each rank persisted its own payload before refusing. Decoding those local payloads reproduces the mismatch without trusting the aggregate transition list. Table/oracle consistency and agreement with earlier local resident hashes give no evidence of stale Store payloads or table-index confusion.

The provenance source check runs **before** the handshake header and `api.weights()` numerical reshard extraction (`integrations/skyrl/weights.py`, `extract_weights`). Therefore this particular failure was already present in captured trainer resident state; it was not created by this step's outgoing resharding, IPC apply, engine decode, or GDN lifecycle.

## Missing evidence and scope

The retained step-12/13 trainer directories contain **no actual tensor dump or checkpoint**. `prepare()` currently saves hashes/table/report only; `.pt` dumping exists in the later outgoing `check()` path, which this refusal never reached. Thus actual floating-point values, per-element differences, ULPs and the correct replica cannot be reconstructed from these artifacts alone. A corrective bundle-only change to dump all local copies of conflicting source fragments has been authorized separately in the cleanup copy; the running-production snapshot is unchanged.

Step-12 scoring hashes precede its optimizer update. Step-13 hashes follow that training phase and restoration into the next sync. The evidence brackets the new replica disagreement to that interval, but does not identify the faulty gradient, optimizer computation, storage transition or collective. Matching ranks 2 and 6 is consistent with the same TP coordinate in two data-parallel replicas; confirm the actual group mapping before treating that as causal localization.
