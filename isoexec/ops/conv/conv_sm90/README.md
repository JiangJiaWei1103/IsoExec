# conv_sm90: deterministic GDN short conv (width 4) on SM90 (H100)

Hand-written CUDA (PTX) kernels for `conv.short`: decode window update, packed varlen prefill with carried
conv state, trainer forward, and a fused VJP. No Triton. Lazy build into
`/mnt/local_storage/isoexec-conv-logprobs-sm90/build/conv-*` (override `ISOEXEC_CONV_SM90_BUILD_DIR`),
`sm_90a`, `--fmad=false --ftz=false`.

```python
from isoexec.ops.conv import conv_sm90 as C
y = C.update(x_ND, conv_state, w, cache_indices=idx, out=x_ND)                       # engine decode (in place)
y = C.varlen(x_TD, w, cu_seqlens=cu, conv_state=st, cache_indices=idx, has_initial_state=has)  # prefill
y = C.conv(x_TD, w, bias, cu_seqlens=cu)                                              # trainer, autograd
```

## Numerical contract (arithmetic version 1)

Per (token, channel), identical in every kernel, so decode == chunked prefill (any split point, including
chunks shorter than the window) == trainer forward, bit for bit, independent of batch, pack position and
execution plan:

- `h3, h2, h1` = previous three inputs of the same sequence (oldest first), else the carried state, else `+0`.
- Operands widened exactly to fp32; `acc = w0*h3; acc += w1*h2; acc += w2*h1; acc += w3*x0` (mul.rn/add.rn,
  no FMA); `acc += bias`; SiLU `acc / (1 + expf(-acc))` (libdevice `expf`, `__fdividef`, no FTZ); one RNE cast.
- Final conv state = last three inputs verbatim (shifted old window for sequences shorter than 3).
- Sequence bounds are read from `cu_seqlens` inside the kernel: no host sync, CUDA-graph capturable.
- Padding lines (`< 0` or `== null_block_id`) are never read or written.

Not bitwise equal to the vendored vLLM Triton pair (bf16 products, `tl.exp` approx, `div.full`, FMA). Engine
and trainer switch together: `integration.install()`, reached from `ops/_dispatch.install_arch_impls` on
the arch whose `FAMILIES["conv"]` row names this package.

Backward: one fused reverse walk per token tile (recomputed pre-activation, SiLU derivative, dx, dw/db
partials). Two execution layouts chosen by size (`ops.bwd_plan`). No bitwise contract; validated against
float64 autograd.

## Design decisions (measured, H100, CUDA-graph mean of 20, ms)

- Execution: token tiles x channel groups; each thread owns 8 channels (one 16-byte bf16 load/store per
  step) and walks its tile with the window in registers. Plan (tile, threads) varies with T; bits never do
  (tested across all compiled plans).
- Weights loaded as packed 16-byte groups instead of scalar loads: decode N=512 0.0114 -> ~0.0061 per
  call (vLLM 0.0065); the scalar weight loads outnumbered the data loads.
- SiLU provider: hardware `exp2f` measured only 2-5% faster than `expf` (T=20480: 0.0968 vs 0.1025; the
  forward is memory-bound, no-activation 0.089) and is an approximation: rejected.
- Forward tile: 8-token tiles win at every production size (T=20480, D=2560: 0.105 vs 0.124 at 32; 64-token tiles are latency-bound, T=2048: 0.047 vs 0.0165).
- State I/O: an in-kernel final-state write from the last tile raced with earlier tiles still reading the old
  window (caught by the split battery). Fix v1: separate write-back launch (+3-6 us). Final: the tile holding
  a sequence's first token owns every state access (computes the <=2 spill tokens, writes after its loop).
- Backward layouts: per-tile CTAs (dw/db partials [tiles, D, 5] folded by ATen) win at T*D > 12M
  (T=20480, D=2048: 0.27 vs 0.32); one CTA per channel group with one thread per tile and shared-memory
  fold wins below (T=2048, D=2048: 0.044 vs 0.060). `exp2f` in the derivative: no gain, not used.

## Gates and benchmarks

`tests/README.md` (claim map); 3-way benchmark in `/mnt/local_storage/logs/conv-sm90-bench-20260917/`.
