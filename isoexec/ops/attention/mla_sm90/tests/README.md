# mla_sm90 conformance and relation suite

The suite is the conformance oracle for `attention.core.mla:sm90_absorbed_segtree` (DESIGN.md, role-free
contract: "One program for every row"). The central relation is `logprob_contract`. Each
relation is a function in `_relations.py` that runs a backend over assembled paged batches and compares
raw bits (integer views, never `torch.equal`) or measures error against `reference.py`.

```bash
PY=/mnt/local_storage/isoexec-build-clean/envs/core/bin/python
cd /home/ray/default/IsoExec
# pytest entry points (GPU tests skip without an SM90 device; kernel tests skip until fwd/bwd import)
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. $PY -m pytest -q isoexec/ops/attention/mla_sm90/tests
# CLI: pass/fail table over backends, JSON report (each relation runs in a child process with a timeout)
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. $PY -m isoexec.ops.attention.mla_sm90.tests.conformance --report out.json
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=. $PY -m isoexec.ops.attention.mla_sm90.tests.conformance \
    --backends flashmla_head,fa3_ns0,fa3_ns1 --relations sensitivity --ctx 32789 --report sens.json
```

Backends: `mla_sm90`, `flashmla_head` (`/mnt/local_storage/flashmla-build/src`), `flashmla_vllm`,
`fa3_ns0`, `fa3_ns1`. Knobs: `--heads`, `--seg` (or `ISOEXEC_MLA_SM90_SEG`), `--ctx`, `--repeats`,
`--timeout`, `--no-isolate`. A failing check reports its name, shape and the first differing index as
`(row, head, column)` with the row's `request@logical_position` label.

## Relations (claim map)

| Relation | Claim | Hazard witness (fails as vacuous if absent) |
|---|---|---|
| `logprob_contract` | For one sequence of 8*SEG+77 tokens (rows reach 9 segments), every row's `out` and `lse` are bitwise equal to its full-prefill row in: decode alone and batched (26 positions at 0/1, tile edges, SEG-1..SEG+1, k*SEG-1..k*SEG+1 up to 8*SEG+1, the last rows); MTP verify s_q = 2 and 4 with the target as the last and the first row of the window; prefill batched behind another request; chunked prefill split at SEG, SEG-1, SEG+1, uniform SEG/SEG-1/SEG+1/2SEG+1/97, mixed edges, random, and all chunks in one call; multi-turn (turn-1 prefill of 3SEG+17 tokens, 2SEG+3 decode steps, turn-2 suffix prefill over the cached prefix, and a full re-prefill as after preemption); the trainer (`mla_sm90_attention` alone without grad and packed with grad in two orders: its 256-dim rows equal `unabsorb_output` of the engine prefill rows and of the decode rows) | `rows_with_8plus_segments`, `multi_turn_generation_beyond_seg` |
| `role_split_detected` | Sensitivity: emulating the retired role split with the real kernel (decode rows at SEG, the same tokens re-prefilled as prompt with a one-segment program) changes every row with border > SEG and no row with border <= SEG. PASS means detected | `role_split_breaks_multi_turn` |
| `batch_composition` | Target rows (8k+21 context) are bit-identical alone, with companions added, removed, reordered, among 63 others, and among ragged query lengths; decode, 7-row and 512-row chunks | target length recorded |
| `decode_vs_multirow` | A decode row equals the same logical row of a multi-row call at long context and across SEG and 2*SEG; also batched decode of all positions | - |
| `chunked_prefill` | Chunked == unchunked: uniform, irregular (tile and SEG edges), random, prefill-then-single-tokens, splits at SEG-1/SEG/SEG+1/2SEG, and all chunks in one call | `rows_beyond_seg` |
| `exec_override` | `grid` plain/packed, `num_parts` 1..1000, `payload`, `reverse` walk, `unit_overhead`, exact and fixed-capacity (CUDA-graph) plans: bits equal to default | `override_variants_exported` |
| `page_permutation` | Physical page ids, table width and table padding are invisible | - |
| `row_placement` | Same request at batch slots 0/2/4 and with `max_seqlen_q` = actual, +37, 4096 | - |
| `repeat` | 50 identical calls are bit-identical | - |
| `boundary_lengths` | Borders 1, 2, 63-65, 127-129, 255-257, SEG-1..SEG+1, 2SEG-1..2SEG+1, 4SEG+64/65, two input seeds: decode alone == batched decode == last row of a multi-row call | lengths recorded |
| `nonfinite_unused_pages` | NaN, +inf, -inf, 6e4 garbage and real future tokens beyond `seqused_k` (last-page tail, table padding, unreferenced pages) do not change bits | `partial_last_page`, `nonfinite_present` |
| `degenerate_shapes` | T=0 with B=0 and B=2, a null lane (1 query row, 0 KV) leaves real rows unchanged and is finite, vLLM profiling shapes (B=256 over an all-zero page 0; T=8192 dummy prefill) | - |
| `cuda_graph` | A decode step (B=8, 2 rows each) captured once with a capacity plan and `out` buffers, replayed 4 times with new lengths, pages and a null lane: bit-identical to eager calls | - |
| `fwd_vs_reference` | `out`, `lse` within tolerance of float64, unit and peaky (3x) queries, full prefill, chunks and decode, borders to 4*SEG+65 | - |
| `op_packing` | `mla_sm90_attention`: per-sequence `y` invariant to packing (the backward is numerical only, not bitwise) | - |
| `op_vs_reference` | `mla_sm90_attention` `y` and all six grads within tolerance of `reference_attention` | - |

`test_contract_cpu.py`: this package declares no impl -- the `sm90_absorbed_segtree` entry is the
FAMILY's, in `ops/attention/spec.py`, alongside `fa3_absorbed_ns1`, and the built registry now holds
both on `attention.core.mla`; the kernel's own `PAGE = 64` stays in `spec.py`. Then the declaration's
contract (version 1, the single declared input `seg_tokens`, no `num_splits` input, no twin class, and
the two recipes digesting differently), lazy exports, reference
self-consistency (dense softmax, invariance to page ids and poison, absorbed == unabsorbed algebra), op argument refusals.

## Hazards (`spec.HAZARDS`)

| Hazard | Exercised by |
|---|---|
| `nonfinite_unused_pages` | `nonfinite_unused_pages` (witness: NaN/inf present in cache, partial last page) |
| `logprob_contract` | `logprob_contract` (witness: 9-segment rows, multi-turn generation crossing SEG) |
| `seg_boundary_lengths` | `boundary_lengths`, `decode_vs_multirow/gen_across_seg`, `logprob_contract` splits at SEG+-1 |
| `phase_dependent_program` | `role_split_detected` (witness: every row with border > SEG changes under the role split) |
| `null_lane_and_empty_batch` | `degenerate_shapes` |
| `occupancy_split_nondeterminism` | `test_sensitivity_gpu.py` (FlashMLA and FA3 ns0 must fail) |
| `bf16_probability_cast` | `fwd_vs_reference` (measured tolerances below) |

## Tolerances (measured, `_relations.TOLERANCES`)

Inputs: q, KV ~ N(0, 1) bf16 ("unit") and q ~ N(0, 9) ("peaky"), scale 1/16, h_q = 5.

| Quantity | Metric | Measured | Tolerance |
|---|---|---|---|
| forward `out` | max abs error / max abs V | FlashMLA HEAD 1.36e-3, FA3 2.79e-3 | 5e-3 |
| forward `lse` | max abs error | FlashMLA 1.03e-5, FA3 2.28e-5 | 1e-4 |
| op `y` | relative Frobenius | bf16 root rounding alone 1.6e-3 | 1e-2 |
| op grads (bf16 operands) | relative Frobenius | bound already used by `ops/attention/tests/test_mla_absorbed_cpu.py` | 2.5e-2 |

The bf16 probability cast makes the forward lossy by design. The tolerances bound the program, not a kernel
bug: a kernel bug (wrong mask, wrong position, lost segment) produces errors of order 1e-1 or more.

## Sensitivity (the suite detects known nondeterminism)

H100, h_q = 5, SEG 512. `F` = fail (detected), `P` = pass.

| Relation | ctx | flashmla_head | flashmla_vllm | fa3_ns0 | fa3_ns1 |
|---|---|---|---|---|---|
| batch_composition | 1045 | F (B=64 decode; 512-row chunks at B=2..6) | F | F | P |
| batch_composition | 2581 | F | F | F | P |
| batch_composition | 8213 | F | F | F | P |
| batch_composition | 32789 | F (decode fails with 1 to 3 companions) | F | F | P |
| batch_composition | 131093 | F (decode fails with 3 companions) | F | F | P |
| decode_vs_multirow | 1045 to 131093 | F | F | F | P |

The full suite at ctx 8213 (logs under `/mnt/local_storage/isoexec-mla-sm90/logs/conformance/`):
FlashMLA also fails `chunked_prefill` and `boundary_lengths` (and `logprob_contract`, below); FA3 ns0 also fails
`row_placement` (`max_seqlen_q` changes the split) and `boundary_lengths`; FA3 ns0 and ns1 both fail
`nonfinite_unused_pages` (NaN V in the last tile reaches the output, the hazard `pack_latent` documents).
Stock FlashMLA never returns for `s_q = 0` with B > 0, so the harness does not call it there.

## Results against mla_sm90

Filled from runs whose outcomes all carry one `witness.kernel_identity` (see "Attribution"). Superseded role-split
results are not listed.

Role-free forward, `fwd_profile_digest` 4896a3e85b530ef2 in every run below. Logs and JSON:
`/mnt/local_storage/isoexec-mla-sm90/logs/conformance/rolefree/`.

| Run | fwd/bwd source digest | Relations | Result |
|---|---|---|---|
| h_q 5, SEG 512 | 88e13117f087ebb5 | all 20 | 20 pass |
| h_q 20, SEG 512 | 88e13117f087ebb5 | all 20 | 20 pass |
| h_q 10, SEG 256 (`logprob_contract`, `role_split_detected`, decode/chunked/boundary, `cuda_graph`) | 88e13117f087ebb5 | 6 | 6 pass |
| h_q 20, SEG 1024 (same 6) | 88e13117f087ebb5 | 6 | 6 pass |
| h_q 10, SEG 512 | ee5eb7d12337f814 | all 20 | 20 pass |
| h_q 10, SEG 512 (`logprob_contract`, backward and op relations) | f1d03b5286eaad97 | 7 | 7 pass |

`logprob_contract`: 46 bitwise checks per run, rows up to 9 segments, no skips. `role_split_detected`: every row
with border > SEG changed under the emulated role split (SEG 512: positions 512, 513, 1024, 1576) and no row with
border <= SEG did. pytest (`tests/` plus `core/tests/test_op_gate_alignment_cpu.py`, h_q 5/10/20, one identity
enforced across the session): 102 passed.

Incumbents, `logprob_contract` at h_q 5, 10 and 20: flashmla_head FAIL, flashmla_vllm FAIL, fa3_ns0 FAIL,
fa3_ns1 PASS. FA3 ns1 is the unsplit chain for every row, which is also role-free (and slow at long-context
decode); FlashMLA first differs at decode row R@64 (index (3, 0, 70)); FA3 ns0 at decode row R@510.

Worst numerical errors (all consistent runs): `out` 2.95e-3 x max|V|, `lse` 2.2e-5, `dq` 3.2e-3, `dkv` 3.3e-3,
op `y` 2.8e-3, op grads 3.7e-3.

## Attribution

Every outcome records `witness.kernel_identity`: the forward `profile_digest()`, a digest of the fwd/bwd sources,
and whether the forward still has the retired `prompt_lens` signature (`ops.kernel_fwd` passes zeros to such a
kernel, which selects the segmented program for every row). A run whose outcomes carry more than one identity was
taken while the kernels were being edited and is not evidence.
