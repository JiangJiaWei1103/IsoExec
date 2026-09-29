# conv_sm90: deterministic GDN short conv (width 4) on SM90 (H100)

Hand-written CUDA (PTX) kernels for `conv.short`: decode window update, packed varlen prefill with carried
conv state, trainer forward, and a fused VJP. No Triton. Lazy build under
`TORCH_EXTENSIONS_DIR/isoexec/conv-sm90` (override `ISOEXEC_CONV_SM90_BUILD_DIR`),
`sm_90a`, `--fmad=false --ftz=false`.

```python
from isoexec.ops.gdn import conv_sm90 as C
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

## Tests

See [tests/README.md](tests/README.md) for numerical and integration coverage.
