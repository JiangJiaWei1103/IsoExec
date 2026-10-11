# logprobs_sm100 gates (recipe v1 and recipe v2)

```bash
CUDA_VISIBLE_DEVICES= .venv-sm100/bin/python -m pytest isoexec/ops/logprobs/logprobs_sm100/tests -k cpu -q
python tools/gpu_lease.py -- .venv-sm100/bin/python isoexec/ops/logprobs/logprobs_sm100/tests/test_logprobs_sm100_gpu.py
python tools/gpu_lease.py -- .venv-sm100/bin/python isoexec/ops/logprobs/logprobs_sm100/tests/test_logprobs_sm100_v2_gpu.py
python tools/gpu_lease.py -- .venv-sm100/bin/python -m pytest isoexec/ops/logprobs/logprobs_sm100/tests/test_full_distribution_gpu.py -q
```

**Two recipes, two gates.** ``sm100_online_leaf8_v1`` (the online normalizer, bit-identical to sm90)
and ``sm100_twopass_leaf8_v2`` (exact max, then a branchless sum) are different numerical programs, so
each is gated separately and neither claims a twin class. `test_logprobs_sm100_gpu.py` gates whichever
recipe `ops.RECIPE` names -- v1 by default -- and `test_logprobs_sm100_v2_gpu.py` pins v2 and re-runs
**every one of those same nine relations** through it, then adds the relations that are about v2 in
particular. That is why v2's gate cannot be weaker than v1's: it is literally v1's assertions.

| Claim | Test |
|---|---|
| Standalone registration (`logprobs.head`, `logprobs.lm_head_slice`, `logprobs.log_softmax`), impl id is the sm100 spelling (never the sm90 one), the three geometry constants (`LEAVES`/`STRIP`/`LANES`) equal logprobs_sm90's, the recipe version has one definition, the arch table selects this package, CPU tensors refused before any kernel runs | `test_contract_cpu.py` |
| `logprobs.lm_head_slice`'s two impls claim the EXISTING `TWIN_PROOFS["logprobs.row_select"]` class (no new registry entry: the class is arch-neutral) | `test_contract_cpu.py::test_lm_head_slice_twins_claim_the_existing_row_select_class` |
| Accuracy vs float64 (random, temperature, adversarially sorted rows that rescale at every column) | `test_logprobs_sm100_gpu.py::test_accuracy_vs_float64` |
| Row invariance for N = 1..513 at arbitrary positions; trainer sampled == engine full row gathered at the target; strided/3-D views; bf16 input == widened fp32 | `test_logprobs_sm100_gpu.py::test_row_batch_and_view_invariance` |
| TP invariance: per-rank leaf states at tp = 2, 4, 8 + exact owner gather == world-1 sampled == engine full row (3 production vocabularies, a masked leaf, an invalid target) | `test_logprobs_sm100_gpu.py::test_tp_shard_invariance` |
| Hazards: -inf masks and empty leaves, all-tied rows, subnormal logits, NaN / +inf / all -inf rows, 1e4 spreads, 3e38 logits, signed zeros; every hazard row is row-invariant bit for bit | `test_logprobs_sm100_gpu.py::test_hazards` |
| CUDA graph replay == eager with changing logits and temperature tensor; forward and backward free of host syncs | `test_logprobs_sm100_gpu.py::test_cuda_graph_and_no_host_sync` |
| Backward vs float64 autograd (fp32, bf16, ignored targets) and shard-local VJP == slice of the full VJP | `test_logprobs_sm100_gpu.py::test_backward_vs_float64` |
| Zero rows (forward + autograd), unsupported vocabulary refused | `test_logprobs_sm100_gpu.py::test_degenerate` |
| Repeat launch on identical input is bit-identical (10 calls) | `test_logprobs_sm100_gpu.py::test_repeat_launch_and_graph_are_deterministic_across_processes_note` |
| Full-distribution observer preserves every production output bit across TP layouts (world 1/2/4/8, 2 vocabularies) | `test_full_distribution_gpu.py` |
| Observer refusals (empty/invalid shapes, non-contiguous fp32, wrong TP bounds) and no periodic reference evaluation | `test_full_distribution_cpu.py` |
| No adapter reference evaluation or additional collectives across 513 calls; counters, temperature, autograd and declines preserved; V1 hook resolves adapters at call time (arch pinned to sm100 so the test proves this package, not the CPU-lane default) | `test_adapter_cpu.py` |
| Round 2's sampled wrapper (no host-side masks at world 1) is bit-identical to round 1's ten-mask shape -- which is still what `logprobs_sm90/ops.py` runs -- forward AND backward, fp32 and bf16, on targets in every leaf and every out-of-range flavour | `test_logprobs_sm100_gpu.py::test_round2_sampled_wrapper_is_bit_identical_to_the_round1_wrapper` |
| `bench_vendor_kernels.py`'s vLLM and SGLang Triton kernels are byte-identical to the upstream trees (re-extracted with `ast`; skipped when the trees are absent) and import nothing but `torch`/`triton` | `test_vendor_kernel_provenance_cpu.py` |
| Both recipes declared (`sm100_online_leaf8_v1` v1, `sm100_twopass_leaf8_v2` v2), neither claiming a twin class; the default rule is keyed on `(dtype, vocab)` and on nothing else; an unmeasured class falls back to v1; `integration.IMPL` tracks `ops.RECIPE` so the declared id names the kernel that runs; `select_recipe` refuses an undeclared recipe | `test_contract_cpu.py` (`test_both_recipes_are_declared_and_neither_claims_a_twin_class`, `test_the_default_recipe_rule_is_keyed_on_dtype_and_vocab_and_never_on_rows`, `test_the_pin_is_a_process_setting_and_the_declared_impl_id_follows_it`) |
| Recipe v2's source differs from v1's ONLY inside the leaf-state block: the row merge, the fused write, the VJP, every `TORCH_CHECK` and every launch configuration are byte-identical text; v2's inner loops contain no conditional over a column value; each extension compiles only its own recipe, so `csrc/logprobs.cu`/`bindings.cpp` cannot acquire a v2 entry point | `test_recipe_v2_source_cpu.py` |
| Recipe v2 passes all nine of v1's GPU relations (accuracy vs fp64, batch/row/view invariance, TP shards at tp 2/4/8, hazards incl. the `m = -inf, v = NaN` row and all -inf rows, graph replay, backward vs fp64, degenerate, 10/10 repeat bits, round-2 wrapper equality) | `test_logprobs_sm100_v2_gpu.py::test_recipe_v2_passes_every_relation_recipe_v1_is_gated_on` |
| v2's leaf maximum equals v1's bit for bit (an exact reducer, 5 vocabularies x 2 dtypes, sorted rows, temperature, hazards); v2's `merge_rows`/`grad_rows` on v1's own leaf states equal v1's bit for bit (the "same program downstream" claim, as bits); the two recipes nevertheless differ, so the version bump is real; both within 1e-5 of float64; the +-0 max tie is the one difference in the max and reaches no output bit | `test_logprobs_sm100_v2_gpu.py` |
| The row-select composition holds under both recipes, and `logprobs.lm_head_slice` (the twin class's actual subject) is recipe-independent | `test_logprobs_sm100_v2_gpu.py::test_the_row_select_relation_is_recipe_invariant` |

Conventions this folder follows (see `isoexec/ops/logprobs/logprobs_sm90/tests/README.md` for the twin
this mirrors):

- `test_contract_cpu.py` / `test_full_distribution_cpu.py` / `test_adapter_cpu.py` /
  `test_source_matches_sm90_cpu.py` / `test_vendor_kernel_provenance_cpu.py` -- declarations,
  monkeypatched host logic and source-text comparisons only, no CUDA extension build.
- `test_full_distribution_gpu.py` -- collected by pytest, skipped without a B200
  (`torch.cuda.get_device_capability() != (10, 0)`).
- `test_logprobs_sm100_gpu.py` / `test_logprobs_sm100_v2_gpu.py` -- plain script batteries driven by their own `main()`, runnable either
  directly (`python test_logprobs_sm100_gpu.py`) or as a pytest module. Its `test_` prefix means a
  default `pytest` already collects it (each function no-ops without a B200), so it is EXEMPT from
  `isoexec/checks/tests/test_gpu_battery_manifest_cpu.py::BATTERIES`/`NOT_RUN_HERE`
  (`_uncollected_battery_files` skips any `test_*.py` file) -- the same standing as
  `logprobs_sm90/tests/test_logprobs_sm90_gpu.py`, which is likewise unlisted there.
- Every GPU run goes through `python tools/gpu_lease.py -- <cmd>`.

**Row-select twin proof on sm100**: `TWIN_PROOFS["logprobs.row_select"]` (isoexec/core/registry.py)
already names `isoexec/ops/logprobs/tests/test_row_select_biteq_cpu.py` (CPU, arch-neutral) and
`isoexec/ops/logprobs/tests/logprobs_head_biteq_gpu.py` (GPU). The GPU half is arch-neutral by
construction -- it calls `eager.head_bf16`/`mm.trainer.mm_impl_id()`, which read back whichever
mm/logprobs package the live arch selected -- so this op agent re-ran it under a B200 lease with
this package (and `mm_sm100`) selected as the sm100 half of that proof; see the top-level README's
"Determinism relations gated" for the run's result. No new `TWIN_PROOFS` key is required.
