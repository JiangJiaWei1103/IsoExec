# rope_sm100 tests: claim map

Run (one SM100 GPU / B200; CPU tests need no GPU; every GPU run through `tools/gpu_lease.py`):

```bash
python tools/gpu_lease.py -- isoexec/.venv-sm100/bin/python -m pytest -q isoexec/ops/attention/rope_sm100/tests
```

Every equality claim compares integer bit views (`ops._testing.bitwise_equal`), never `torch.equal`.
`test_forward_gpu.py` and `test_backward_gpu.py` are `rope_sm90/tests`' own files (same claims, same
shapes/geometries) with only the arch guard, import path and one vendored-reference import adapted for
this package -- see `rope_sm90/tests/README.md` for the identical claim table; it is not restated here
verbatim to avoid the two drifting out of sync silently. What is sm100-specific:

| Claim | Test |
|---|---|
| Registry wiring is deliberately not done yet (`IMPLS == ()`) | `test_contract_cpu.py::test_no_impls_declared_yet` |
| Impl ids follow the sm90 spelling, under the new arch, and are never the sm90 ids | `test_contract_cpu.py::test_impl_ids_follow_the_sm90_spelling_under_the_new_arch` |
| Every hazard this package's battery claims (same set as sm90) is named in README.md | `test_contract_cpu.py::test_hazards_match_sm90_and_are_documented` |
| `reference.py` is sm90's transcription object-identical, not a redrifted copy | `test_contract_cpu.py::test_reference_recipe_is_sm90s_recipe_verbatim` |
| `common.cuh`'s scalar numerics are byte-identical to sm90's modulo the namespace name | `test_contract_cpu.py::test_csrc_scalar_numerics_are_byte_identical_to_sm90` |
| Forward recipe identity, invariance (batch composition, TP head slicing, decode/prefill/trainer parity, CUDA graph replay, non-contiguous/misaligned operands, MRoPE, IEEE hazards, degenerate shapes) | `test_forward_gpu.py` (ported from `rope_sm90/tests/test_forward_gpu.py`) |
| Backward: exact fp32 calculus vs float64 autograd, connectivity, CUDA-graph capturable, loose TE agreement | `test_backward_gpu.py` (ported from `rope_sm90/tests/test_backward_gpu.py`) |
| **Every selectable execution plan produces the same bits as `rope_sm90`'s ownership** -- fused plans 0 and 1..8 across 5 CTA widths and both grid forms, rope at 4 pair counts and 5 CTA widths, over 3 dtypes x 7 (head_dim, rotary_dim) pairs x 2 gain conventions x 2 weight dtypes, both pair layouts, MRoPE, `table=None`, strided/misaligned/packed-column views, the in-place path, the IEEE hazard operands, and the backward's saved `inv` and gradients | `test_plan_equivalence_gpu.py` (this package's own) |
| **In place equals out of place under every plan**, and in place refuses autograd and refuses an operand it would have to clone | `test_plan_equivalence_gpu.py::test_qk_inplace_equals_out_of_place_under_every_plan`, `::test_qk_inplace_refuses_autograd_and_misaligned_operands` |
| **The model modules hand these kernels the right operands** -- `Attention`'s fused stage owns both ops and its core's q/k is bit-for-bit the kernel on the raw projection views; same token in a different pack, same bits; the trainer backward reaches the norm weights; MLA's gather path equals interleaved-in/neox-out bit for bit; and the stage's bits are plan-independent | `test_integration_gpu.py` (this package's own; ported from `rope_sm90`'s file minus its dispatch-table assertions) |
| **The deferred wiring is pinned as deferred** -- the sm100 rope row names this package and the seam refuses because `IMPLS == ()`; without the row the table falls back to eager | `test_integration_gpu.py::test_the_sm100_rope_row_exists_and_still_refuses`, `::test_a_seam_that_does_not_select_the_family_keeps_the_existing_bindings` |
| Kernel time at or below vLLM on B200 at every serving and training shape, 10 nonreplaying in-process CUPTI samples per provider per row, all providers in ONE interleaved rotation in one process (vLLM's own stable-ABI cubin loaded into the pinned interpreter), fence-delimited calls, and an NVML thermal/clock gate plus a fixed canary that invalidates a row rather than publishing a throttled number | `../benchmark.py`, driven by `bench_driver.py` (not pytest files and not named `*_gpu.py`, so outside `isoexec/checks/tests/test_gpu_battery_manifest_cpu.py`'s manifest requirement by construction rather than by an edit to that file; see README.md "Measurement method" and "Measured results") |

Not ported, and it is the deferred registry pass rather than a gap in these kernels:
`rope_sm90/tests/test_integration_gpu.py`'s assertions **about the dispatch table** -- that
`trainer_op_table(cfg)` resolves this package's impl ids, and that removing the family row falls back to
eager with those ids absent. Those are claims about `spec.IMPLS` and `ops/_dispatch`, i.e. about the pass
this brief defers; everything else in that file is ported above.
