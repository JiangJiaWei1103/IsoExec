# gdn_cpr_sm90 performance

The 2026-09-28 quiet-H100 snapshot **does not meet the vendor-speed target**:
41/48 many-sequence rows and 45/60 total rows fail. Acceptance compares each
unrounded automatic-dispatch latency with the faster of FlashInfer and FLA,
without filtering slow rows or selecting a favorable forced mode.

| Model | Many-sequence failures | Regular failures | Total failures |
|---|---:|---:|---:|
| Qwen3.5-35B-A3B | 21/24 | 1/6 | 22/30 |
| Qwen3.6-27B | 20/24 | 3/6 | 23/30 |

All 360 recorded CPR output comparisons across automatic/forced modes and saved
forwards are bitwise equal; the benchmark reports no arm errors. These are
snapshot results, not a new qualification of subsequent source changes.

The [60-row CSV](benchmarks/20260928/comparison.csv) retains unrounded timings in
microseconds for automatic, two-pass, fused, prepared, FlashInfer and FLA paths,
plus September 27 automatic-dispatch timings and acceptance results. The
[summary](benchmarks/20260928/summary.json) retains counts. See the
[snapshot README](benchmarks/20260928/README.md) for provenance and reproduction,
and the [archive instructions](benchmarks/README.md) for complete raw arms,
correctness checks, earlier candidates and baseline measurements.

The run used an otherwise idle H100 SXM (132 SMs), strided post-convolution
q/k/v views, five warmups and 20 timed CUDA-graph replays. Model runs were
sequential and share kernel and benchmark-host hashes. The metadata records
software versions, device information, commands and hashes.

Trainer rows time forward with all backward saves. FlashInfer is output-only,
so this target compares different amounts of work; FLA autograd-forward and
output-only trainer-geometry timings remain in the archived raw JSON. Engine
arms export final state and start fresh each replay; FlashInfer uses a persistent
zero initial state, and FLA includes final-state export.

Automatic dispatch selected prepared for 32/60 rows and two-pass for 28/60;
fully fused remained opt-in. The measured prepared policy requires host lengths,
N >= 16, N × Hv >= 64, all lengths > 64, mean <= 1280 and max <= twice the mean.
The prepared path computes WY operands in parallel, then walks each sequence
with state on chip; it still writes a WY workspace.

Separate sweep/output launches removed the former shared-memory role transitions.
Regular-shape latency increased 0.7–10.0% versus the September 27 snapshot;
these are differences between runs, not an attribution of all variation to the
split. September 27 failed 42/48 many-sequence and 46/60 total rows. Earlier
no-regression claims apply only to their dated sources. See the
[sanitizer audit](diagnostics/README.md) and [qualification](QUALIFICATION.md)
for checked cases and limits; timing evidence is not sanitizer qualification.
