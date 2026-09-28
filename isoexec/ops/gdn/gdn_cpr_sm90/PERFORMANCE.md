# gdn_cpr_sm90 performance

## Latest quiet-GPU measurements: 2026-09-28, separate sweep/output launches

The strict vendor target remains **unmet: 41/48 many-sequence rows fail**, or **45/60 rows**
including regular shapes. Acceptance uses every unrounded row and the faster of FlashInfer and FLA.
The breakdown is 21/24 many + 1/6 regular failures for 35B, and 20/24 many + 3/6 regular for 27B.
All 360 CPR output comparisons across auto/forced modes and saved forwards are bitwise equal;
there are no benchmark-arm errors. The two-pass path now launches sweep and output separately,
removing the shared-memory role transitions associated with the previous unresolved racecheck
warnings. See the current [sanitizer audit](diagnostics/README.md) for exact checked cases and limits.

These measurements use the same quiet H100 GPU, software versions, strided post-convolution inputs,
5 warmups, 20 timed CUDA-graph replays, and vendor semantics as the September 27 snapshot below.
The saved-trainer rows time the actual forward with all backward saves; FlashInfer is output-only.
Raw JSON separately includes output-only trainer geometry and FLA autograd forward with saves.
Host dispatch remains prepared for known lengths when N >= 16, N × Hv >= 64, all lengths > 64,
mean <= 1280 and max <= twice the mean; otherwise it selects two-pass. It selects prepared for
32/60 rows and two-pass for 28/60. Fully fused remains opt-in. The trainer runtime now carries host
boundaries through SequenceContext into this dispatch; the benchmark already supplied them before.

**The sanitizer fix has a measured performance cost.** The regular few-sequence rows below change
by +0.7% to +10.0% versus the previous final dispatch snapshot.
These are measurements across two runs, not a claim that all variation is caused by the kernel split.
The historical no-regression statement in the September 27 section does not apply to this source.

Durable evidence: [all raw rows and provenance](benchmarks/20260928/README.md),
[complete forced-mode table](benchmarks/20260928/comparison.md),
[unrounded CSV](benchmarks/20260928/comparison.csv), and
[exact acceptance summary](benchmarks/20260928/summary.json). Both model runs have identical
kernel and benchmark-host source hashes. September 27 evidence is preserved separately.

### Complete many-sequence grid

Times are microseconds. Prior is September 27 final dispatch; Auto is the current selected path.
Change is Auto / Prior − 1. Ratio is Auto / min(FlashInfer, FLA). Trainer rows include saves.

#### 35B engine

| Pack | Mode | Prior | Auto | Change | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T=8192 16x512 | prepared | 96.8 | 97.2 | +0.5% | 88.4 | 139.1 | 97.8 | 65.3 | 136.0 | 1.487 |
| T=8192 32x256 | prepared | 87.6 | 87.4 | -0.1% | 98.6 | 93.0 | 87.8 | 62.1 | 146.6 | 1.408 |
| T=8192 64x128 | prepared | 98.5 | 99.2 | +0.7% | 108.6 | 105.6 | 99.4 | 85.4 | 167.9 | 1.162 |
| T=8192 128x64 | two_pass | 122.8 | 128.2 | +4.4% | 127.7 | 131.4 | 122.1 | 117.6 | 210.0 | 1.090 |
| T=8192 256x32 | two_pass | 179.1 | 181.3 | +1.2% | 181.5 | 251.9 | 226.2 | 195.8 | 320.8 | 0.926 |
| T=8192 512x16 | two_pass | 280.4 | 272.0 | -3.0% | 273.6 | 428.6 | 374.0 | 350.4 | 545.6 | 0.776 |
| T=20480 16x1280 | prepared | 187.9 | 187.9 | -0.0% | 191.9 | 322.0 | 186.9 | 116.3 | 299.3 | 1.616 |
| T=20480 32x640 | prepared | 161.0 | 164.7 | +2.3% | 200.4 | 186.6 | 164.3 | 99.0 | 315.0 | 1.664 |
| T=20480 64x320 | prepared | 174.8 | 179.3 | +2.6% | 216.1 | 199.5 | 179.5 | 122.2 | 334.7 | 1.467 |
| T=20480 128x160 | prepared | 229.7 | 235.2 | +2.4% | 281.5 | 274.3 | 236.1 | 166.4 | 389.5 | 1.414 |
| T=20480 256x80 | prepared | 316.1 | 314.8 | -0.4% | 353.0 | 340.2 | 310.3 | 243.7 | 503.6 | 1.292 |
| T=20480 512x40 | two_pass | 392.9 | 385.5 | -1.9% | 385.2 | 490.0 | 453.4 | 372.7 | 646.3 | 1.034 |

#### 35B trainer with saves

| Pack | Mode | Prior | Auto | Change | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T=8192 16x512 | prepared | 154.5 | 151.7 | -1.8% | 194.5 | 150.1 | 151.7 | 72.5 | 225.9 | 2.092 |
| T=8192 32x256 | prepared | 155.2 | 154.1 | -0.7% | 192.9 | 150.9 | 153.9 | 83.3 | 232.6 | 1.850 |
| T=8192 64x128 | prepared | 159.1 | 158.4 | -0.4% | 198.7 | 151.0 | 161.0 | 101.7 | 243.7 | 1.557 |
| T=8192 128x64 | two_pass | 150.0 | 151.8 | +1.2% | 151.8 | 147.4 | 161.5 | 128.6 | 267.0 | 1.181 |
| T=8192 256x32 | two_pass | 210.7 | 215.6 | +2.3% | 215.8 | 334.1 | 282.4 | 206.9 | 375.7 | 1.042 |
| T=8192 512x16 | two_pass | 353.7 | 341.0 | -3.6% | 341.6 | 530.6 | 481.6 | 359.0 | 598.8 | 0.950 |
| T=20480 16x1280 | prepared | 338.3 | 336.6 | -0.5% | 424.2 | 365.1 | 336.4 | 143.8 | 521.7 | 2.340 |
| T=20480 32x640 | prepared | 339.0 | 339.8 | +0.2% | 428.7 | 367.9 | 336.5 | 159.5 | 540.0 | 2.131 |
| T=20480 64x320 | prepared | 342.5 | 343.9 | +0.4% | 426.4 | 363.0 | 342.8 | 176.9 | 553.2 | 1.945 |
| T=20480 128x160 | prepared | 420.1 | 421.2 | +0.3% | 469.5 | 599.8 | 414.4 | 215.2 | 617.0 | 1.957 |
| T=20480 256x80 | prepared | 511.8 | 515.6 | +0.7% | 537.1 | 678.5 | 522.6 | 299.1 | 727.4 | 1.724 |
| T=20480 512x40 | two_pass | 442.8 | 425.2 | -4.0% | 424.4 | 680.7 | 563.9 | 405.2 | 797.2 | 1.049 |

#### 27B engine

| Pack | Mode | Prior | Auto | Change | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T=8192 16x512 | prepared | 116.1 | 115.5 | -0.5% | 127.2 | 151.5 | 116.1 | 73.6 | 186.0 | 1.570 |
| T=8192 32x256 | prepared | 126.8 | 126.7 | -0.1% | 140.5 | 161.0 | 127.2 | 87.5 | 202.4 | 1.448 |
| T=8192 64x128 | prepared | 134.3 | 134.5 | +0.1% | 153.3 | 143.7 | 134.2 | 111.2 | 224.1 | 1.209 |
| T=8192 128x64 | two_pass | 177.5 | 184.1 | +3.7% | 184.0 | 182.8 | 167.7 | 161.5 | 269.6 | 1.140 |
| T=8192 256x32 | two_pass | 254.9 | 248.9 | -2.4% | 249.2 | 355.6 | 314.7 | 275.8 | 396.5 | 0.902 |
| T=8192 512x16 | two_pass | 393.7 | 391.3 | -0.6% | 389.9 | 618.8 | 529.4 | 503.9 | 666.3 | 0.777 |
| T=20480 16x1280 | prepared | 228.7 | 230.2 | +0.7% | 274.5 | 318.4 | 227.7 | 128.9 | 392.3 | 1.786 |
| T=20480 32x640 | prepared | 247.5 | 240.1 | -3.0% | 278.1 | 337.7 | 247.8 | 148.5 | 419.8 | 1.617 |
| T=20480 64x320 | prepared | 247.2 | 248.1 | +0.4% | 311.1 | 284.7 | 243.9 | 162.3 | 430.3 | 1.528 |
| T=20480 128x160 | prepared | 330.0 | 326.2 | -1.2% | 383.6 | 379.3 | 326.2 | 223.7 | 507.5 | 1.458 |
| T=20480 256x80 | prepared | 448.3 | 445.5 | -0.6% | 547.3 | 483.1 | 440.9 | 341.7 | 640.2 | 1.304 |
| T=20480 512x40 | two_pass | 556.1 | 562.5 | +1.2% | 563.3 | 712.2 | 652.6 | 535.9 | 809.2 | 1.050 |

#### 27B trainer with saves

| Pack | Mode | Prior | Auto | Change | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T=8192 16x512 | prepared | 222.0 | 225.8 | +1.7% | 278.9 | 293.0 | 225.2 | 109.0 | 297.6 | 2.073 |
| T=8192 32x256 | prepared | 213.0 | 213.4 | +0.2% | 281.0 | 221.6 | 212.0 | 112.1 | 305.8 | 1.903 |
| T=8192 64x128 | prepared | 215.0 | 215.3 | +0.1% | 293.7 | 218.2 | 216.5 | 138.8 | 320.4 | 1.551 |
| T=8192 128x64 | two_pass | 201.3 | 204.1 | +1.4% | 203.8 | 210.2 | 219.8 | 177.9 | 352.5 | 1.147 |
| T=8192 256x32 | two_pass | 301.8 | 289.4 | -4.1% | 289.3 | 488.4 | 399.8 | 290.4 | 499.1 | 0.997 |
| T=8192 512x16 | two_pass | 490.0 | 485.5 | -0.9% | 485.3 | 773.7 | 693.6 | 516.8 | 817.0 | 0.940 |
| T=20480 16x1280 | prepared | 522.4 | 521.4 | -0.2% | 599.3 | 704.3 | 513.7 | 228.0 | 677.3 | 2.286 |
| T=20480 32x640 | prepared | 477.6 | 477.9 | +0.0% | 605.5 | 535.5 | 471.0 | 212.9 | 687.7 | 2.244 |
| T=20480 64x320 | prepared | 479.3 | 481.0 | +0.4% | 581.1 | 527.3 | 474.8 | 235.9 | 705.8 | 2.039 |
| T=20480 128x160 | prepared | 600.9 | 593.1 | -1.3% | 711.0 | 853.6 | 586.0 | 298.7 | 785.3 | 1.986 |
| T=20480 256x80 | prepared | 742.8 | 747.0 | +0.6% | 813.8 | 975.6 | 736.4 | 419.6 | 954.0 | 1.780 |
| T=20480 512x40 | two_pass | 613.7 | 595.1 | -3.0% | 597.2 | 974.4 | 815.7 | 584.0 | 1050.4 | 1.019 |

### Regular-shape cost

| Model | Site | Pack | Prior | Auto | Change | Faster vendor | Acceptance |
|---|---|---|---:|---:|---:|---:|---|
| 35B | engine | T=2048 [2048] | 54.4 | 55.9 | +2.8% | 101.2 | pass |
| 35B | engine | T=4096 [2048, 2048] | 64.2 | 65.8 | +2.6% | 117.3 | pass |
| 35B | engine | T=10240 5x2048 | 109.7 | 120.4 | +9.7% | 134.9 | pass |
| 35B | trainer saves | T=2048 [2048] | 68.3 | 69.2 | +1.3% | 108.6 | pass |
| 35B | trainer saves | T=8192 [3100, 1900, 2600, 592] | 195.8 | 211.5 | +8.0% | 184.7 | fail |
| 35B | trainer saves | T=20480 [10240, 5900, 3100, 1240] | 468.3 | 509.3 | +8.8% | 580.2 | pass |
| 27B | engine | T=2048 [2048] | 60.2 | 60.7 | +0.7% | 109.1 | pass |
| 27B | engine | T=4096 [2048, 2048] | 79.8 | 84.5 | +6.0% | 123.0 | pass |
| 27B | engine | T=10240 5x2048 | 141.9 | 156.1 | +10.0% | 137.7 | fail |
| 27B | trainer saves | T=2048 [2048] | 92.5 | 95.4 | +3.1% | 119.1 | pass |
| 27B | trainer saves | T=8192 [3100, 1900, 2600, 592] | 278.5 | 281.8 | +1.2% | 196.3 | fail |
| 27B | trainer saves | T=20480 [10240, 5900, 3100, 1240] | 651.7 | 671.4 | +3.0% | 592.5 | fail |

Reproduce with the command in [the snapshot README](benchmarks/20260928/README.md).

## Historical quiet-GPU measurements: 2026-09-27, before the split

**The following section describes its dated snapshot only.** Its performance, test count and
unresolved-warning statements are historical; use the September 28 section and current audit above.

The requested performance target is **not met**. With the current host dispatch, **42 of 48 many-sequence
rows** are slower than the faster of FlashInfer and FLA; including the regular shapes, **46 of 60 rows**
fail the strict acceptance check. There is no rounding tolerance or latency filtering in that check.
All 360 comparisons of CPR outputs across dispatched/forced modes and trainer-save variants are bitwise
equal, and every CPR arm passes its numerical comparison against FlashInfer. The full test suite passes
**430 tests**, including backward tests, and focused full-chunk-specialization
memcheck, racecheck, and synccheck runs pass. General two-pass role-overlay racecheck still reports async
write/write warnings under investigation; see the [diagnostic audit and reproducers](diagnostics/README.md).
The whole package is not claimed sanitizer-clean. The full-chunk
specialization has been adopted. The requested vendor-performance target remains unmet.

Measurements use a quiet H100 SXM GPU with 132 SMs, strided q/k/v views of a post-convolution `mixed_qkv`
row, CUDA graph replay, 5 warmups and 20 timed runs. Software: PyTorch `2.14.0.dev20260620+cu130`,
Triton `3.7.1+git5d6048aa`, FlashInfer `0.6.12`, and vLLM `1.0.0.dev20260620+cu130`. The JSON metadata
records GPU identity, clocks at benchmark start, power limit, source hashes, and the command. Both model
runs have identical kernel and host-source hashes. These measurements are separate from the historical
contended measurements below.

`Auto` is the actual public-path dispatch. `Two-pass`, `Fused`, and `Prepared` are paired forced-mode
measurements of the same inputs. Fully fused retains its state and operands on chip while one CTA walks
a sequence/head. Prepared first computes WY operands in parallel, then one CTA walks the sequence/head
with state on chip and prefetched operand tiles; it still writes a WY workspace. The measured dispatch
selects prepared when host lengths are available, N >= 16, N × Hv >= 64, every sequence exceeds 64 tokens,
mean length <= 1280, and maximum length <= twice the mean. It otherwise selects two-pass. Across these
60 rows it selects prepared 32 times and two-pass 28 times; it does not automatically select fully fused.
The fully fused next-chunk raw-input prefetch trial was rejected after measurements. The adopted
prepared pipeline overlaps loading the next chunk's precomputed WY operands with its current state/output
step; it does not implement the requested fully fused raw-input pipeline.

**Trainer tables below time `trainer_forward` with all backward saves** (`cpr_train` in JSON), including
the original baseline column. Output-only prefill at trainer head counts is separately retained as `cpr`;
for example, 35B's 64 × 320-token row takes 260.9 us for output-only prefill and 342.5 us with trainer saves.
FlashInfer has no corresponding training-save arm, so the requested faster-of-both-vendors target compares
saved trainer forward against an output-only floor. `fla_train` provides a separate autograd-forward
comparison in the raw data. Engine arms all export final state and start fresh on every replay; FlashInfer
uses a persistent zero initial state, and FLA includes final-state export. Baseline and candidate use this
same corrected harness; the older tables used different state/setup semantics.

Durable data: [35B raw rows](benchmarks/20260927/qwen3_5_35b_a3b.json),
[27B raw rows](benchmarks/20260927/qwen3_6_27b.json),
[35B metadata](benchmarks/20260927/qwen3_5_35b_a3b.metadata.json),
[27B metadata](benchmarks/20260927/qwen3_6_27b.metadata.json),
[acceptance summary](benchmarks/20260927/summary.json), and
[all-row CSV comparison](benchmarks/20260927/comparison.csv). Original baseline rows and their source
metadata are stored beside these files with the `baseline_` prefix. The raw JSON includes eager timings,
output-only trainer arms, FLA autograd-forward arms, and every forced-mode timing without filtering.
The earlier v2 candidate snapshot is preserved under
[interim-final-v2](benchmarks/20260927/interim-final-v2/README.md).

### Complete many-sequence grid

All times are microseconds; `Ratio` is Auto / min(FlashInfer, FLA), so values above 1 fail. `Original`
is the quiet-GPU archived two-pass implementation, not the old contended numbers. Table values are
rounded for display; acceptance uses the unrounded JSON values. Engine TP8 uses (Hk,Hv) = (2,4)/(2,6),
trainer TP4 uses (4,8)/(4,12), for 35B/27B respectively; K = V = 128.

#### Qwen3.5-35B-A3B: engine prefill

| Pack (T; N × length) | Mode | Original | Auto | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 16 × 512 | prepared | 105.6 | 96.8 | 106.4 | 138.4 | 95.8 | 64.3 | 135.4 | 1.506 |
| 8192 32 × 256 | prepared | 99.6 | 87.6 | 94.3 | 93.4 | 87.7 | 61.8 | 145.2 | 1.417 |
| 8192 64 × 128 | prepared | 111.0 | 98.5 | 105.8 | 104.7 | 99.4 | 82.4 | 166.9 | 1.195 |
| 8192 128 × 64 | two_pass | 123.0 | 122.8 | 122.9 | 132.1 | 122.5 | 117.2 | 208.8 | 1.048 |
| 8192 256 × 32 | two_pass | 182.1 | 179.1 | 181.3 | 245.4 | 224.7 | 195.9 | 320.8 | 0.914 |
| 8192 512 × 16 | two_pass | 282.8 | 280.4 | 280.7 | 424.2 | 372.3 | 349.0 | 545.8 | 0.803 |
| 20480 16 × 1280 | prepared | 209.3 | 187.9 | 202.6 | 322.5 | 186.7 | 115.4 | 300.0 | 1.628 |
| 20480 32 × 640 | prepared | 226.0 | 161.0 | 225.8 | 181.9 | 161.0 | 97.0 | 310.0 | 1.659 |
| 20480 64 × 320 | prepared | 214.5 | 174.8 | 197.2 | 194.1 | 174.5 | 119.7 | 330.1 | 1.460 |
| 20480 128 × 160 | prepared | 265.1 | 229.7 | 255.6 | 265.4 | 230.1 | 163.2 | 383.4 | 1.408 |
| 20480 256 × 80 | prepared | 375.5 | 316.1 | 399.1 | 338.9 | 315.1 | 242.7 | 501.3 | 1.303 |
| 20480 512 × 40 | two_pass | 396.4 | 392.9 | 398.6 | 487.2 | 452.6 | 377.0 | 653.9 | 1.042 |

#### Qwen3.5-35B-A3B: trainer forward with saves

| Pack (T; N × length) | Mode | Original | Auto | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 16 × 512 | prepared | 201.5 | 154.5 | 184.1 | 155.9 | 154.5 | 72.4 | 226.6 | 2.135 |
| 8192 32 × 256 | prepared | 199.9 | 155.2 | 179.5 | 153.5 | 155.0 | 83.8 | 232.9 | 1.853 |
| 8192 64 × 128 | prepared | 207.3 | 159.1 | 184.9 | 152.4 | 158.1 | 102.1 | 243.3 | 1.559 |
| 8192 128 × 64 | two_pass | 160.7 | 150.0 | 149.9 | 146.6 | 161.1 | 128.8 | 265.0 | 1.164 |
| 8192 256 × 32 | two_pass | 223.1 | 210.7 | 210.4 | 332.6 | 283.1 | 206.4 | 375.6 | 1.021 |
| 8192 512 × 16 | two_pass | 379.2 | 353.7 | 354.1 | 528.4 | 480.1 | 357.2 | 593.9 | 0.990 |
| 20480 16 × 1280 | prepared | 480.5 | 338.3 | 449.4 | 363.8 | 335.8 | 143.3 | 531.7 | 2.361 |
| 20480 32 × 640 | prepared | 510.6 | 339.0 | 479.3 | 369.9 | 337.4 | 157.6 | 539.3 | 2.151 |
| 20480 64 × 320 | prepared | 501.8 | 342.5 | 446.9 | 364.8 | 338.6 | 176.2 | 551.9 | 1.944 |
| 20480 128 × 160 | prepared | 531.5 | 420.1 | 510.0 | 589.6 | 416.4 | 214.4 | 612.9 | 1.959 |
| 20480 256 × 80 | prepared | 618.8 | 511.8 | 603.3 | 669.8 | 511.4 | 296.3 | 723.4 | 1.728 |
| 20480 512 × 40 | two_pass | 458.6 | 442.8 | 437.6 | 683.9 | 565.4 | 402.9 | 804.2 | 1.099 |

#### Qwen3.6-27B: engine prefill

| Pack (T; N × length) | Mode | Original | Auto | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 16 × 512 | prepared | 144.6 | 116.1 | 144.8 | 150.7 | 115.5 | 71.8 | 185.3 | 1.616 |
| 8192 32 × 256 | prepared | 136.0 | 126.8 | 134.3 | 158.9 | 126.4 | 86.9 | 202.2 | 1.460 |
| 8192 64 × 128 | prepared | 157.4 | 134.3 | 150.5 | 144.7 | 134.8 | 111.3 | 223.9 | 1.207 |
| 8192 128 × 64 | two_pass | 179.2 | 177.5 | 176.9 | 180.7 | 167.7 | 161.0 | 270.0 | 1.102 |
| 8192 256 × 32 | two_pass | 257.4 | 254.9 | 254.1 | 356.4 | 316.1 | 275.9 | 397.7 | 0.924 |
| 8192 512 × 16 | two_pass | 395.5 | 393.7 | 392.3 | 619.5 | 532.4 | 503.6 | 668.0 | 0.782 |
| 20480 16 × 1280 | prepared | 293.3 | 228.7 | 290.3 | 319.8 | 228.1 | 129.4 | 399.1 | 1.768 |
| 20480 32 × 640 | prepared | 323.8 | 247.5 | 326.0 | 336.9 | 243.6 | 146.1 | 416.2 | 1.694 |
| 20480 64 × 320 | prepared | 350.1 | 247.2 | 354.2 | 283.6 | 246.3 | 163.7 | 432.9 | 1.510 |
| 20480 128 × 160 | prepared | 434.0 | 330.0 | 441.5 | 383.4 | 329.8 | 225.3 | 509.7 | 1.465 |
| 20480 256 × 80 | prepared | 484.2 | 448.3 | 553.5 | 490.5 | 447.4 | 345.9 | 640.1 | 1.296 |
| 20480 512 × 40 | two_pass | 558.6 | 556.1 | 556.1 | 707.1 | 652.3 | 534.7 | 804.6 | 1.040 |

#### Qwen3.6-27B: trainer forward with saves

| Pack (T; N × length) | Mode | Original | Auto | Two-pass | Fused | Prepared | FlashInfer | FLA | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 16 × 512 | prepared | 272.9 | 222.0 | 250.4 | 284.5 | 225.7 | 107.6 | 292.1 | 2.063 |
| 8192 32 × 256 | prepared | 281.4 | 213.0 | 262.3 | 222.2 | 212.2 | 112.4 | 305.4 | 1.894 |
| 8192 64 × 128 | prepared | 306.8 | 215.0 | 274.4 | 218.9 | 213.7 | 137.7 | 321.2 | 1.562 |
| 8192 128 × 64 | two_pass | 217.3 | 201.3 | 201.0 | 210.4 | 218.1 | 178.3 | 353.4 | 1.129 |
| 8192 256 × 32 | two_pass | 313.2 | 301.8 | 301.0 | 480.2 | 394.7 | 291.8 | 492.4 | 1.034 |
| 8192 512 × 16 | two_pass | 517.3 | 490.0 | 490.0 | 766.8 | 691.4 | 513.7 | 807.8 | 0.954 |
| 20480 16 × 1280 | prepared | 691.6 | 522.4 | 654.1 | 715.5 | 520.7 | 228.7 | 675.8 | 2.285 |
| 20480 32 × 640 | prepared | 715.7 | 477.6 | 676.3 | 536.5 | 476.7 | 213.1 | 688.5 | 2.242 |
| 20480 64 × 320 | prepared | 696.9 | 479.3 | 617.4 | 518.8 | 476.2 | 238.3 | 702.7 | 2.011 |
| 20480 128 × 160 | prepared | 707.1 | 600.9 | 732.3 | 855.2 | 591.4 | 298.7 | 794.9 | 2.012 |
| 20480 256 × 80 | prepared | 897.0 | 742.8 | 904.6 | 947.8 | 736.3 | 423.4 | 951.3 | 1.755 |
| 20480 512 × 40 | two_pass | 630.0 | 613.7 | 605.9 | 984.2 | 807.8 | 581.1 | 1064.1 | 1.056 |

### Regular-shape regression check

These few-sequence packs select two-pass. Trainer times include backward saves. No measured row is slower
than the archived baseline in this run. The largest saved-trainer improvements are 510.6 → 339.0 us
(1.506×) for 35B and 715.7 → 477.6 us (1.498×) for 27B, both at 32 × 640 tokens.
This improvement does not satisfy the vendor target.

| Model | Site | Packed lengths | Original (us) | Auto (us) | Faster vendor (us) | Acceptance |
|---|---|---|---:|---:|---:|---|
| 35B | engine | T=2048 [2048] | 55.2 | 54.4 | 99.3 | pass |
| 35B | engine | T=4096 [2048, 2048] | 65.1 | 64.2 | 117.1 | pass |
| 35B | engine | T=10240 5x2048 | 114.6 | 109.7 | 134.4 | pass |
| 35B | trainer saves | T=2048 [2048] | 74.6 | 68.3 | 107.9 | pass |
| 35B | trainer saves | T=8192 [3100, 1900, 2600, 592] | 201.8 | 195.8 | 185.2 | fail |
| 35B | trainer saves | T=20480 [10240, 5900, 3100, 1240] | 498.4 | 468.3 | 581.7 | pass |
| 27B | engine | T=2048 [2048] | 61.1 | 60.2 | 108.6 | pass |
| 27B | engine | T=4096 [2048, 2048] | 85.0 | 79.8 | 123.8 | pass |
| 27B | engine | T=10240 5x2048 | 154.9 | 141.9 | 137.6 | fail |
| 27B | trainer saves | T=2048 [2048] | 104.7 | 92.5 | 118.8 | pass |
| 27B | trainer saves | T=8192 [3100, 1900, 2600, 592] | 281.5 | 278.5 | 195.7 | fail |
| 27B | trainer saves | T=20480 [10240, 5900, 3100, 1240] | 666.2 | 651.7 | 586.5 | fail |

The exact failure breakdown is 21/24 many + 1/6 regular for 35B, and 21/24 many + 3/6 regular for 27B.

### Reproduction and snapshot provenance

Run each model separately on an otherwise idle GPU. The acceptance option deliberately exits nonzero
for this snapshot; it writes the raw JSON and metadata before exiting.

```bash
CUDA_VISIBLE_DEVICES=3 \
ISOEXEC_FLA_SOURCE=/home/ray/default/flash-linear-attention \
ISOEXEC_GDN_CPR_SM90_BUILD_DIR=/mnt/local_store/isoexec-gdn-cpr-sm90/final-full/build \
TORCH_EXTENSIONS_DIR=/mnt/local_store/cache/torch_extensions \
TRITON_CACHE_DIR=/mnt/local_store/cache/triton \
TMPDIR=/mnt/local_store/tmp MAX_JOBS=4 \
/mnt/local_store/venvs/vllm-pinned/bin/python \
  -m isoexec.ops.gdn.gdn_cpr_sm90.bench \
  --model qwen3_5_35b_a3b --sections many,prefill,train_fwd \
  --require-vendor-parity \
  --out /mnt/local_store/isoexec-gdn-cpr-sm90/final-dispatch
# Repeat with --model qwen3_6_27b.
```

Full local artifacts: `/mnt/local_store/isoexec-gdn-cpr-sm90/final-dispatch/`.
Archived original source: `/mnt/local_store/isoexec-gdn-cpr-sm90/resume-20260927/baseline/`.
The baseline launcher `/mnt/local_store/isoexec-gdn-cpr-sm90/resume-quiet-baseline/run_archived.py`
loads that archived extension source with the corrected benchmark harness; original grid/regular runs
are under `resume-quiet-baseline/archived/` and `resume-quiet-baseline/regular/`. Source hashes in the durable
metadata identify exactly which snapshot each result measures; rerunning after kernel changes produces
new results and must not silently overwrite the provenance of these tables.

## Historical contended measurements and profiling notes

**Everything below describes earlier source and shared-GPU runs.** These timings, old dispatch decisions,
and previous interpretations are retained as profiling history. They are not the quiet final baseline above
and do not establish current performance acceptance or sanitizer status.

**Status of these numbers:** measured 2026-09-27 on an H100 (SXM, 132 SMs) **shared with a running RL
job** (vLLM + Megatron at 90-100% utilization on every GPU, time-sliced). Absolute microseconds are
inflated and noisy (eager rows most of all); every comparison is same-process and interleaved, so the
ratios are the meaningful part. Retake on a quiet GPU with:

```bash
ISOEXEC_GDN_CPR_SM90_BUILD_DIR=<build dir> CUDA_VISIBLE_DEVICES=<gpu> \
  python -m isoexec.ops.gdn.gdn_cpr_sm90.bench --model qwen3_5_35b_a3b --out <dir>   # also --model qwen3_6_27b
```

(FLA from `ISOEXEC_FLA_SOURCE`; `--sections decode,prefill,train_fwd,many,train_fwd_bwd`.) Shapes:
Qwen3.5-35B-A3B (hk 16, hv 32, K = V = 128): engine TP8 (hk 2, hv 4) for decode and prefill, trainer
TP4 (hk 4, hv 8); Qwen3.6-27B (hk 16, hv 48: hv/hk = 3). Arms, identical inputs (q/k/v views of one
post-conv `mixed_qkv` row): `cpr` this family (the mode `choose_prefill_mode` picks: the two passes);
`fused` this family's fused mode, forced; `FI` vLLM 0.22's FlashInfer chunked prefill after
`fused_post_conv_prep` (and its recurrent decode kernel); `FLA` upstream `chunk_gated_delta_rule`;
`gdn_sm90` the strict-recurrence family; `old CPR` the retired Triton chain (eager only). "graph" = CUDA
graph replay.

### Prefill and trainer forward (us, CUDA graph)

| site | shape | cpr | FlashInfer | FLA | gdn_sm90 | old CPR (eager) |
|---|---|---|---|---|---|---|
| prefill | T=2048 (1 x 2048) | **52.9** | 119.1 | 93.5 | 314.6 | 882.5 |
| prefill | T=4096 (2 x 2048) | **61.6** | 123.3 | 105.8 | 493.6 | 882.9 |
| prefill | T=10240 (5 x 2048) | **112.1** | 136.6 | 167.8 | 674.6 | 1089.4 |
| train fwd | T=2048 (hv 8) | **60.0** | 116.8 | 103.3 | 483.6 | 901.9 |
| train fwd | T=8192 [3100,1900,2600,592] | **154.6** | 184.0 | 235.5 | 970.2 | 1783.1 |
| train fwd | T=20480 [10240,5900,3100,1240] | **389.4** | 572.1 | 609.1 | 3317.0 | 4144.3 |

Over the faster of FLA and FlashInfer: 1.77x, 1.72x, 1.22x, 1.72x, 1.19x, 1.47x; over `gdn_sm90` 5.9-8.5x.
The fused mode, forced, takes 1.1-6.0 ms here (a handful of items for 132 SMs: it has no chunk
parallelism). Qwen3.6-27B (hv/hk = 3, 1.5x the value heads):

| site | shape | cpr | FlashInfer | FLA | gdn_sm90 |
|---|---|---|---|---|---|
| prefill | T=2048 | **60.2** | 130.9 | 97.1 | 499.0 |
| prefill | T=4096 | **83.9** | 132.6 | 115.7 | 570.2 |
| prefill | T=10240 (5 x 2048) | 156.8 | **144.3** | 200.9 | 757.9 |
| train fwd | T=2048 (hv 12) | **82.1** | 125.5 | 116.1 | 570.0 |
| train fwd | T=8192 [3100,1900,2600,592] | 230.0 | **198.1** | 315.3 | 1330.3 |
| train fwd | T=20480 [10240,5900,3100,1240] | **535.3** | 596.3 | 713.0 | 5993.3 |

Where the time goes (globaltimer per CTA): pass 1 costs ~14 us per (chunk, head) CTA alone on an SM,
~18 us two per SM (loads 3.1, norms + gate chain 3.1, KK/KQ 2.3, blocked X solve 5.4, xu/xw 0.8, u/w
0.8, stores 1.0 us); T=8192 pass 1 72 us + pass 2 73 us (the longest chain 49 chunks). At hv 12 pass 1 has
1.5x the CTAs and the 27B T=10240 / T=8192 shapes fall 1.09x / 1.16x behind FlashInfer.

### Many sequences (us, CUDA graph)

Equal-length packs, N = 16..512 at T = 8192 and 20480. `ratio` = cpr over the faster of FlashInfer and FLA.

| site | shape | cpr | fused | FlashInfer | FLA | ratio |
|---|---|---|---|---|---|---|
| engine prefill (hk 2, hv 4) | T=8192 16x512 | 104.0 | 293.5 | 66.3 | 117.5 | 1.57 |
| engine prefill (hk 2, hv 4) | T=8192 32x256 | 96.9 | 163.7 | 66.0 | 120.4 | 1.47 |
| engine prefill (hk 2, hv 4) | T=8192 64x128 | 108.7 | 128.0 | 93.5 | 126.0 | 1.16 |
| engine prefill (hk 2, hv 4) | T=8192 128x64 | **122.5** | 123.1 | 141.2 | 135.3 | 0.91 |
| engine prefill (hk 2, hv 4) | T=8192 256x32 | **180.7** | 216.1 | 244.3 | 191.4 | 0.94 |
| engine prefill (hk 2, hv 4) | T=8192 512x16 | **280.6** | 356.5 | 448.2 | 307.7 | 0.91 |
| engine prefill (hk 2, hv 4) | T=20480 16x1280 | 207.4 | 715.9 | 119.7 | 283.4 | 1.73 |
| engine prefill (hk 2, hv 4) | T=20480 32x640 | 226.0 | 370.0 | 102.9 | 286.1 | 2.20 |
| engine prefill (hk 2, hv 4) | T=20480 64x320 | 209.8 | 282.0 | 133.6 | 293.9 | 1.57 |
| engine prefill (hk 2, hv 4) | T=20480 128x160 | 262.9 | 324.4 | 190.0 | 319.6 | 1.38 |
| engine prefill (hk 2, hv 4) | T=20480 256x80 | 368.2 | 396.8 | 295.0 | 380.0 | 1.25 |
| engine prefill (hk 2, hv 4) | T=20480 512x40 | **394.5** | 416.7 | 470.0 | 407.1 | 0.97 |
| trainer fwd (hk 4, hv 8) | T=8192 16x512 | 156.7 | 290.0 | 72.4 | 223.8 | 2.16 |
| trainer fwd (hk 4, hv 8) | T=8192 32x256 | 161.5 | 209.6 | 87.8 | 233.6 | 1.84 |
| trainer fwd (hk 4, hv 8) | T=8192 64x128 | 172.7 | 194.5 | 112.6 | 243.8 | 1.53 |
| trainer fwd (hk 4, hv 8) | T=8192 128x64 | **113.1** | 155.2 | 149.3 | 260.6 | 0.76 |
| trainer fwd (hk 4, hv 8) | T=8192 256x32 | **163.9** | 231.4 | 245.9 | 372.2 | 0.67 |
| trainer fwd (hk 4, hv 8) | T=8192 512x16 | **292.8** | 398.3 | 440.7 | 598.3 | 0.66 |
| trainer fwd (hk 4, hv 8) | T=20480 16x1280 | 379.5 | 703.3 | 146.4 | 524.1 | 2.59 |
| trainer fwd (hk 4, hv 8) | T=20480 32x640 | 413.5 | 516.8 | 162.3 | 532.0 | 2.55 |
| trainer fwd (hk 4, hv 8) | T=20480 64x320 | 409.4 | 499.7 | 189.2 | 545.3 | 2.16 |
| trainer fwd (hk 4, hv 8) | T=20480 128x160 | 426.4 | 535.4 | 240.9 | 609.0 | 1.77 |
| trainer fwd (hk 4, hv 8) | T=20480 256x80 | 517.0 | 613.3 | 340.8 | 726.6 | 1.52 |
| trainer fwd (hk 4, hv 8) | T=20480 512x40 | **341.6** | 474.2 | 487.3 | 790.1 | 0.70 |

27B trainer (hv 12), same pattern: 64x128 260.7 vs FlashInfer 153.4; 128x64 **158.4** vs 211.3; 256x32
**248.2** vs 357.8; 512x16 **413.9** vs 648.7; T=20480 64x320 595.0 vs 257.7, 128x160 587.1 vs 331.3,
256x80 733.4 vs 492.1, 512x40 **487.5** vs 711.8.

Reading: FLA is behind cpr on every row. FlashInfer wins every pack whose sequences span two or more
chunks with 16-256 of them: its kernel runs one CTA per (sequence, head) with everything on chip, and
there N x hv fills the machine. Sequences of at most 64 tokens (the right column blocks) are cpr's: their
single chunk starts from the zero state, so pass 2 has no recurrence left. The fused mode runs this
family's per-chunk work per item, serially -- 24 us of pass-1 work plus 17 us of state step and outputs
per chunk per CTA (globaltimer) -- and is slower than the two passes on every row, so
`choose_prefill_mode` keeps the two passes. The floor under both modes is the pass-1 chunk: the pass-1
kernel of T=20480 64x320 alone is 174 us, about FlashInfer's whole 189. See README, "Gaps".

Changes behind the many-sequence rows (A/B, graph us, before -> after): sweep roles grouped for packs of
many short sequences (tN256 342 -> 277, tN512 636 -> 505); zero-start chunks read `U` and zeros and have no
sweep role when idle (tN256 -> 177, tN512 -> 297); the last chunk's output units write the output slot's
open rows when roles are grouped or idle (pN256 324 -> 177); `GROUP_ROLES` 1 (every role starts at once;
tN128 122 -> 110, pN64 119 -> 106). Regular shapes within ~1 us of before.

### Trainer forward + backward (GPU kernel time per step, us)

Kernel time summed per iteration from an nsys trace, each arm's kernels identified by their GPU time
window (the backward runs on autograd's thread, so NVTX attribution misses it); per-kernel minima over
3-6 rounds of 10 iterations (the shared GPU swings single rounds by up to 2x). Inputs as the trainer
passes them: q/k/v strided views of one `mixed_qkv` row, hk = 4, hv = 8. (Measured before this round's
changes; the forward kernels are unchanged on these shapes.)

| shape | FLA fwd | cpr fwd | cpr trainer fwd (saves) | FLA fwd+bwd | **cpr fwd+bwd** | cpr fwd+bwd, `save_states=False` |
|---|---|---|---|---|---|---|
| T=2048 [2048] | 102 | 52 | 63 | 329 | **233 (1.41x)** | 277 (1.19x) |
| T=8192 [3100,1900,2600,592] | 237 | 149 | 191 | 747 | **569 (1.31x)** | 640 (1.17x) |
| T=20480 [10240,5900,3100,1240] | 614 | 384 | 470 | 1943 | **1420 (1.37x)** | 1639 (1.19x) |

(T=20480's FLA forward and cpr forward columns are from a quieter run of the same script; their rows in
this run were inflated by the co-tenant.)

Reconciliation: FLA's forward kernel sum (237 us at T=8192: `fwd_h` 62, kkt+solve 40, `o` 39, w/u 27,
l2norm 13, three strided-input copies 48, gates 5) equals its graph wall time (241); it is the same
standalone and inside fwd+bwd. The earlier "cpr 743 vs FLA 713" had our backward re-run FLA's forward
prologue (copies, norms, kkt+solve) and FLA's own recompute (w/u, `fwd_h`); both are gone.

What the backward runs now (T=8192): FLA's `dhu` 99, `dqkwg` 106, `prepare_wy_repr_bwd` 72, `dv_local`
25, gate/beta backward and cumsum ~10, and one pass of ours for the dq/dk group sums over each key
head's value heads fused with the l2norm backward (`csrc/backward.cu`, ~25 us; FLA spends 84 us on those
sums as three `torch.sum` reductions, 7 on an add and 18 on the l2norm backward). Nothing of the forward
runs. The forward pays ~40 us for writing the saves (`h` and `v_new` by the output workers from their
operand buffers, `w`, A, the norms and contiguous v by pass 1's trainer instantiation).
`save_states=False` keeps FLA's footprint (q/k/v/A) and re-runs FLA's `recompute_w_u` (30) and `fwd_h`
(63) in the backward.

### Decode (us per step, 16-step CUDA graphs)

`warm` = consecutive steps; `cold-L2` = a 96 MB write evicts L2 before every step (as a model's other
layers do; the flush's own time is subtracted) -- the production-relevant latency. cpr's cost depends
on the row `j` within the chunk (it reads rows `[0, j)`): per chunk quarter, and `amortized` = the mean
over a chunk, which includes exactly one boundary step. `boundary extra` = the in-kernel resync
(`S_{c+1}` and `S^` written) over an interior step.

| N | cpr warm | cpr cold | gdn_sm90 warm | gdn_sm90 cold | native warm | native cold | cpr rows 0-15 / 16-31 / 32-47 / 48-63 | boundary extra | cpr eager | sm90 eager | native eager |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **4.6** | **4.8** | 4.7 | 5.8 | 4.4 | 4.7 | 4.1 / 4.8 / 4.5 / 5.0 | -15.6 | 45.7 | 8.9 | 8.5 |
| 8 | **4.8** | **5.8** | 5.3 | 6.2 | 5.0 | 5.9 | 4.2 / 5.0 / 4.7 / 5.4 | 2.2 | 48.4 | 136.9 | 8.9 |
| 32 | **6.1** | **8.6** | 8.0 | 10.8 | 7.2 | 9.6 | 5.1 / 6.0 / 6.0 / 7.1 | 7.2 | 9.8 | 12.1 | 25.1 |
| 64 | **8.2** | **13.2** | 14.2 | 19.5 | 10.3 | 14.8 | 6.4 / 7.7 / 8.5 / 10.2 | 14.4 | 11.4 | 18.3 | 28.3 |
| 128 | **17.3** | **24.1** | 29.9 | 36.7 | 18.8 | 26.7 | 11.9 / 14.7 / 17.5 / 25.2 | 33.2 | 17.7 | 33.6 | 64.2 |
| 256 | **35.0** | **39.5** | 69.9 | 69.7 | 49.7 | 49.4 | 24.2 / 32.6 / 36.8 / 46.2 | 62.4 | 34.6 | 73.7 | 54.5 |
| 512 | **62.7** | **66.6** | 279.8 | 291.7 | 94.3 | 93.9 | 45.3 / 56.2 / 65.4 / 84.0 | 124.1 | 57.2 | 268.8 | 99.2 |

Eager columns on the shared GPU carry single outliers (here cpr N=1 45.7, N=8 48.4; gdn_sm90 N=8 136.9, N=512
268.8; native N=128 64.2); the graph columns are stable run to run (bench9 / bench12 / bench13 within 0.1-0.4 us
below N=128).

Reading: cpr beats `gdn_sm90` at every N, warm and cold (N=1: 4.6 vs 4.7 warm, 4.8 vs 5.8 cold; N=8: 4.8 vs
5.3 / 5.8 vs 6.2; N >= 32: 1.3-4.5x), and native from N=8 up (N=512: 63 vs 94). Native's N=1 step (4.4 warm)
is the one faster point: its kernel is one fp32 state read away from its output, while a CPR step is a
dependent chain (slot -> position -> rows -> key products -> X row -> w -> S^w -> delta -> output). Rows 0-15
of a chunk (no earlier X blocks) run at 4.1 us; the w/u chains issue all their fragment loads before the
first MMA (one code path per step count). With 64-step graphs (graph overhead amortized for every arm):
N=1 cpr 4.33, gdn_sm90 4.42, native 4.09; N=8 4.45 / 5.04 / 4.68. The boundary step
costs one fp32 state read and write (160 KB per head) -- at N=512, +124 us once per 64 steps, +1.9 us
amortized (the N=1 boundary column is inside the shared GPU's noise).

### Per-phase costs (clock64, thread 0, contended)
Decode, N=1, split 4, row 5: slot index at ~1.8K cycles from kernel start (common to every kernel:
constant bank, instruction cache), position +0.35K (L2), key-side rows +0.9K, then norms/gate 0.5K,
KK/KQ 0.4K, L/M/X/xu/xw 1.0K, w/u 0.55K, S^ chain 0.4K, output 0.35K, append 0.5K.
Prefill sweep, per interior chunk: S^ -> smem 0.15-0.28K, stage wait 0.1K (0.4K under load), D^T chain
+ u loads 0.3-0.4K, deltas 0.3K + stmatrix 0.13K, S update 0.36-0.45K.
Pass 1 per CTA (T=2048): loads + gates 4.1K, norms + G 4.6K, L/M 3.2K, X diagonal 1.3K, X earlier blocks
7.5K, xu/xw 1.3K, u/w 2.9K, stores 2.0K.

### Rejected alternatives (measured; contended GPU, same-process A/B unless noted)

| idea | result | why |
|---|---|---|
| Token recurrence over the 64-token chunk for outputs (instead of chunk form) | 75/322/504/1215 us vs native 118/136/185/562 | the output phase alone loses at every size |
| Decode: speculative whole-buffer loads before `pos` (with a finiteness invariant, later with register masks) | N=1..16 identical to row-only loads (warm and cold L2) | `pos` is an L2 hit once the slot index is; the invariant also failed a NaN-poison test by design |
| Decode: cluster launch with a cluster barrier ordering the position update | +0.3-0.7 us at N = 1..8 | replaced by per-CTA position copies |
| Decode: `S^` as row-major scalar loads | N=512 j=0 74 -> 46 us with the fragment image | 64 stride-256 LDGs per thread hit the LSU limit |
| Prefill: PDL overlap of pass 1 with the sweep | pass 1 triggering at CTA start: p2048 +0.3, p4096 +1.2, p10240 -1.2..+0.6, t2048 +2.8, t8192 -1.5..-3, t20480 -2..-2.4 us | the dependent grid launches only when pass 1's last wave starts; it saves the launch gap and nothing else |
| Prefill: sweep on a side stream spinning on pass-1 flags | deadlock (legacy default stream + blocking pool streams; Megatron's `CUDA_DEVICE_MAX_CONNECTIONS=1`) | cross-stream spin-waits are not forward-progress safe |
| Prefill: sweep primary + PDL pass-1 secondary | deadlock (the secondary is not scheduled while the primary spins) | |
| Two consumer warpgroups (state / outputs) in one sweep CTA | 69.7 vs 70.4 (T2048), 434 vs 430 (T20480) | tensor pipe and smem bandwidth shared on one SM |
| Consumers copying `S^`/deltas to the workspace themselves | p2048 66 -> 75 | the copies sit on the chain |
| Cluster multicast of W/k^/gates to the 4 slab CTAs of a head | p2048 66 -> 79, t20480 410 -> 523 | the four CTAs run in lockstep on the slowest stage release |
| Staged prefill: pass 1 of stage i+1 on a side stream beside the sweep of stage i | p10240 112 -> 137-199, t8192 157 -> 182-197, t20480 398 -> 423-446 | every stage's sweep pays ramp + output tail and runs ~1.5x slower beside pass-1 CTAs |
| Sweep CTAs alone on their SMs by a 1-CTA/SM grid | chain 0.63 us/chunk, but p10240 110 -> 154 | output CTAs starve (replaced by SM-aware role claims) |
| Wider sweep (16 rows) for many-sequence packs under the SM-aware claims | p10240 111 -> 123, t8192 155 -> 175 | 8 CTAs per head exceed the SMs; pairs of chains share SMs |
| Pass 1 persistent (work counter, TMA row loads, next item prefetched, WGMMA u/w) | pass-1 kernel p2048 17.9 -> 18.7, p4096 19.6 -> 23.6, p10240 49.7 -> 57.3, t8192 72.2 -> 72.0 us | the next item's q fits only after the u/w chains (no free 16 KB at the 2-CTA/SM limit); the first item also pays the cold-code cost |
| Pass 1 with one 512-thread CTA per two value heads of a key head (shared norms, KK/KQ once) | pass-1 kernel p10240 49.6 -> 54.8, t8192 72.5 -> 76.0, t20480 174.2 -> 184.0 us | one CTA per SM runs its 16 warps through the same phase at once: the shared ~18% does not pay for losing the overlap of two 8-warp CTAs |
| Pass 1 at one CTA per SM (a probe) | pass-1 kernel t8192 72.5 -> 108 us (per CTA 18.6 -> 13.7 us) | the phases are latency-bound: two CTAs per SM overlap each other |
| Pass 1's KK/KQ as WGMMA chains (m64n64 per product, or m64n32 halves sharing the decay) | pass-1 kernel p10240 49.5 -> 51.5..56.6, t8192 72.5 -> 73.8..80.4 us | the epilogue (decays, L, M), not the products, is the cost |
| Pass 1 rows by TMA tensor loads instead of cp.async | +-1 us | the copy issue was not the bottleneck; the wave's burst is |
| Sweep: skipping the zero-state delta chain and a stateless sequence's last boundary update inside the step | +9..30 us on the regular shapes, nothing on many-sequence packs | branches in the step cost the chains' register allocation |
| Sweep roles: a `GROUPED` kernel instantiation, a non-inlined `sweep_cta`, GROUP_ROLES 2/4/8 | no gain / p2048 +12 us / worse or tied | |
| Fused mode: two issue points per slab step (D and output-seed chains together, boundary and output chains together), geometry in shared memory | tN64 188 -> 193, tT64 461 -> 487 | |
| Mini-boundaries every 16 rows | impossible under the recipe | `d~` needs `e(G_63 - G_i)` |
| Chunk size 16 | ~-6 us/step at N=512 decode, ~2x slower prefill | the sweep's sequential steps x4 |
