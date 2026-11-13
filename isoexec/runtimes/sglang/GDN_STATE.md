# GDN state on SM90

IsoExec's SGLang integration uses request-owned open-chunk buffers by default on SM90. Each mamba
slot stores the fp32 boundary state, cached rounding bits, position and convolution
window. The fp32 upper/lower bits are stored separately without losing any bits.
The open-chunk buffers are allocated once per active request instead of per mamba
slot. Cached states and their radix-cache keys use absolute 64-token boundaries.

For Qwen3.5-0.8B with five mamba slots per request, the state cost excluding
pool padding/bookkeeping changes from 246,251,520 to 121,208,832 bytes per request
(50.8% less).

At PP1 with automatic mamba sizing and the radix cache enabled, request-owned
state can consume some KV budget to retain the request capacity that native GDN
state would permit. Every slot and open-chunk byte remains charged to the same
GPU memory budget. The candidate is kept only when the remaining KV pool fits
at least the configured context length, maximum prefill batch and two KV tokens
per admitted request. An explicit mamba slot count is retained. This changes the
mamba/KV byte partition; it does not shrink or quantize state. Set
`ISOEXEC_SGLANG_GDN_REQUEST_CAPACITY=0` to retain the earlier partition.

The startup `GDN request capacity` line records old/new slot counts, the request
cap, remaining KV tokens and added state bytes. Record retractions alongside
throughput: long-context workloads can prefer the larger original KV pool.

## H200 validation

- Use the existing H200 launcher and its automatic request sizing. This change
  does not remove or alter launcher request/CUDA-graph limits.
- Restart the server so the source-hashed CUDA extensions and the new state
  layout are loaded together. Finish compilation in the untimed workload.
- The optimization is enabled by default. To compare the previous full records,
  set `ISOEXEC_SGLANG_GDN_REQUEST_STATE=0` in the actual server process environment;
  launchers may remove this variable from their parent environment.
- Record resolved R, mamba slots, allocated state bytes, KV tokens, graph coverage,
  TTFT, TPOT, throughput, retractions and compilation during the measured window.

Validation completed on H100: 453 GDN tests, 33 related CPU tests and three
FlashInfer metadata guard tests passed. A 405-token prompt split into 80-token
prefills produced bitwise-equal output tokens/logprobs cold and after cache reuse.

H200 performance is not yet verified. The H100 7.99 s / 6,985 tok/s observation
is preliminary: its measured window changed eight replay-index JIT cache files,
and its baseline came from another allocation. Fixed-batch GDN decode profiling
also remains slower with request-owned state; lower memory cost is the benefit
being evaluated end to end.

Run the relevant tests in the pinned SGLang environment:

```sh
python -m pytest -q isoexec/runtimes/sglang/tests/test_state_rows_cpu.py isoexec/runtimes/sglang/tests/test_state_pool_cpu.py isoexec/runtimes/sglang/tests/test_inputs_cpu.py
python -m pytest -q isoexec/ops/gdn/gdn_cpr_sm90/tests
```
