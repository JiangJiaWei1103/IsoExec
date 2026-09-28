# logprobs_sm90: deterministic fp32 log-softmax on SM90 (H100)

Hand-written CUDA (PTX) kernels for the engine's full-row fp32 logprobs and the trainer's sampled-token
logprob with a fast VJP. No Triton. The extension builds lazily on first call under
`TORCH_EXTENSIONS_DIR/isoexec/logprobs-sm90` (override:
`ISOEXEC_LOGPROBS_SM90_BUILD_DIR`) with `sm_90a`, `--fmad=false --ftz=false`.

```python
from isoexec.ops.logprobs import logprobs_sm90 as lp
full = lp.full_logprobs(logits_fp32_NV, temperature=temp_tensor)          # engine, [N, V] fp32
lps  = lp.sampled_logprobs(shard, target, vocab_start_index=r * V_local, group=tp_group)  # trainer, autograd
```

## Numerical contract (arithmetic version 1)

One logical row gets the same bits for any row count, row position, chunking, TP degree (1/2/4/8), phase
(engine full row vs trainer sampled) and input dtype (bf16 is widened exactly).

1. `V % 64 == 0`. The row is `G = 8` contiguous leaves of `L = V/8` columns; a TP rank owns `8/tp` whole
   leaves.
2. A leaf is cut into 8-column strips; strip `q` belongs to lane `q % 256`. Each lane runs an fp32 online
   normalizer over its strips ascending, columns ascending: `v > m: s = s*expf(m-v) + 1, m = v`;
   `v != -inf: s = s + expf(v-m)`. `add.rn/sub.rn/mul.rn`, CUDA libdevice `expf`, no FMA, no FTZ.
3. Leaf state: `M_g = max m_l` (exact; NaN never wins), `S_g` = ascending fp32 chain over the 256 lanes
   of `s_l * expf(m_l - M_g)`; a lane with `m_l = -inf, s_l = +0` is absent (+0).
4. Row merge in double: `M = max M_g`, `w_g = S_g * exp(M_g - M)` (+0 for an empty leaf, NaN for a leaf
   of NaNs), tree `((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7))`, `logS = log(w)` (NaN if `M = -inf`),
   `L32 = RN32(logS)`.
5. `logprob = (v - M) - L32` in fp32, for every column (full row) and the sampled column (trainer).
6. Temperature: `v = __fdiv_rn(x, t)`, bitwise equal to ATen's true divide by an fp32 tensor.

TP: ranks all-gather their leaf states (bytes only) and the sampled raw logit is summed with `-0.0`
fills on non-owners (exact). No max all-reduce, no cross-rank float reduction. Backward:
`dx = g*(onehot - exp(x - lse))`, `lse = M + logS` (double) saved from the forward; one read and one
write per column, no intermediates; no bitwise contract.

This recipe is not bitwise equal to ATen or the removed Kahan leaf-tree recipe. Engine and trainer
call the same adapters directly; `integration.bind`, reached through `ops/_dispatch`, records the
selected recipe on both host tables. The adapters do not evaluate reference functions or introduce
periodic checks. Existing callers handle unsupported-layout declines.

## Tests

See [tests/README.md](tests/README.md) for numerical and integration coverage.
