# SM90 arithmetic version 1 gates

Run `python -m pytest -q isoexec/ops/moe/moe_sm90/tests` with a matching CUDA toolkit.
GPU tests skip gracefully without an SM90 device. Tests import `bitwise_equal`
and `assert_hazard_exercised` from the repository's current `ops._testing` API.

| Claim | Evidence in `test_sm90.py` |
|---|---|
| FC1 numerical accuracy | Independent FP32 reference, BF16/FP16, output and K tails |
| FC2 rounds each leaf and preserves the balanced tree | Integer-view comparison against separately evaluated leaves; aligned two/four/eight-way shard composition |
| Batch and output-shard invariance | Same row at different M positions, expert populations and output-column shards |
| Scheduling variants agree | Singleton decode versus larger cooperative tiles, multiple K segment sizes, ragged and empty experts |
| Routing placement cannot affect the answer | Dispatch inverse checks, ordered combine oracle, whole-MoE singleton comparisons |
| Capture/replay and resume | CUDA graph replay with changing routes, including all routes selecting one expert |
| Null and degenerate lanes | Empty batches, empty experts, partial tiles, aligned strided views and rejected layouts |
| Fused FC1 rounding | Independent activation/probability reference and cross-schedule singleton equality |
| Floating-point hazards are present | Explicit BF16 subnormal, negative-zero combine, repeated expert IDs, and a witness that leaf rounding changes FC2 |
| Gradients are not silently lost | Differentiable calls rejected; inference/no-grad result remains bitwise equal |
| Large expert counts | 513 experts exercise multiple CUB scan chunks and inverse-map bijection |
| Nonfinite neighbors | A finite row remains identical when all its batchmates contain NaNs |

`test_contract_cpu.py` verifies the standalone registry declarations and CPU
refusals. No twin-class claim to the old Triton provider is made. The unified
expert binding and its EP transport form have a separate SM90 arithmetic class.

`test_integration.py` checks gradient/no-gradient forward bits, all four VJPs,
empty expert gradients, and 2/4/8-way ETP leaf composition. The multi-process
`examples/validation/gate_ep.py` exercises actual EP transport and model backward.

`cross_build.py` writes exact CPU inputs and output bits for 30 cases, covering
both dtypes, three population regimes and five segment sizes. Write in the first
environment and check in the second; keep the tensor archive outside the source
workspace:

```bash
python -m isoexec.ops.moe.moe_sm90.tests.cross_build --write /path/reference.pt
python -m isoexec.ops.moe.moe_sm90.tests.cross_build --check /path/reference.pt
```

Use the corresponding interpreter and matching `CUDA_HOME` for each command.
This checks 90 outputs. It does not claim portability to untested compiler
versions or GPU architectures. [Qualification results](../qualification.json)
record the tested environments and sanitizer results.


`test_tp8.py` covers the K64 single-leaf dispatch, routed FC1, tiny metadata
plans, compact-root widening, duplicate routes, graph population changes,
unaligned output views, and activation-gradient connectivity. Public `fc2`
continues to return FP32 roots; compact storage is an explicit consumer option.

`benchmark_tp8.py` is an eight-process CUDA-graph benchmark using the production
owner combine. It includes communication and checks output bytes against a saved
reference. See [TP8 measurements](../TP8_PERFORMANCE.md) for the qualified shapes,
commands and exclusions.
# moe/tests

Claim -> test:
- `moe.experts:fused` `bitwise_equal_to: batched_bmm` -> `moe_fused_vs_bmm_gpu.py` (1 GPU, VLLM_BATCH_INVARIANT=1)
- `moe.router:fused_o2` `bitwise_equal_to: deterministic` -> `moe_router_fused_o2_gpu.py` (1 GPU, VLLM_BATCH_INVARIANT=1)
- `moe.experts:grouped_cublaslt` `bitwise_equal_to: batched_bmm` -> NO TEST HERE: the impl module and its battery remain in the private repo.

CPU envelopes (pytest): permute/dispatch `test_fused_permute_cpu.py`, `test_dense_scatter_install_cpu.py`;
combine `test_combine_fold_cpu.py`, `test_leaftree_wire_cpu.py`, `test_oc_*.py`, `test_owner_*.py`;
router `test_router_cast_cache_cpu.py`; experts/backward
`test_batched_experts_branches_cpu.py`, `test_invariant_tax_engagement_cpu.py`,
`test_fc2_ingemm_geometry_cpu.py`; wires `test_a2a_wire_cpu.py`, `test_flat_stage_bitwise.py`.
