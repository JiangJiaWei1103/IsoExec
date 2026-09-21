# logprobs_sm90: deterministic fp32 log-softmax on SM90 (H100)

Hand-written CUDA (PTX) kernels for the engine's full-row fp32 logprobs and the trainer's sampled-token
logprob with a fast VJP. No Triton. The extension builds lazily on first call into
`/mnt/local_storage/isoexec-conv-logprobs-sm90/build/logprobs-*` (override:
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

## Recipe choice: measured alternatives (H100, V = 248320, CUDA-graph mean of 20 incl. ~9 us replay floor)

| candidate | N=1 | N=32 | N=512 | max err vs f64 | verdict |
|---|---|---|---|---|---|
| two sweeps (exact leaf max, then sum exp(x-M)), 256 lanes, fp32 acc | 0.020 | 0.053* | 0.76 | 2.2e-6 | rejected: 3 reads + 1 write, slower at large N |
| two sweeps, 1024 lanes, fp64 acc | 0.028 | 0.063 | 0.72 | 2.1e-6 | rejected |
| online normalizer, 1024 lanes, fp64 acc | 0.036 | 0.065 | 0.81 | 2.7e-6 | rejected: fp64 accumulation 1.5x slower leaf pass |
| online normalizer, 1024 lanes, fp32 acc | 0.028 | 0.058 | 0.67 | 2.7e-6 | rejected: slower than 256 lanes at N=512 |
| **online normalizer, 256 lanes, fp32 acc** | 0.028 | 0.053 | 0.60 | 2.7e-6 | **chosen** (single read sweep) |
| native `log_softmax(dim=-1, dtype=fp32)` | 0.057 | 0.094 | 0.70 | - | reference |

(*) one noisy outlier (0.26) observed for this cell. Output formula: `float((double(x) - M) - logS)`
cost 0.45 ms of write pass at N=512 vs 0.39 ms for fp32 `(x - M) - L32` (1.9e-6 vs 2.3e-6 max error):
fp32 chosen. `__fdividef` temperature was rejected: not bitwise equal to ATen's divide; `__fdiv_rn` is.
64 lanes: N=1 latency 0.035 ms (chains too long). Adversarial ascending rows (rescale at every column)
keep max error at 3.9e-6.

## Gates and benchmarks

See `tests/README.md` for the claim map and `/mnt/local_storage/logs/logprobs-sm90-bench-20260917/`
for the 3-way benchmark (`report_sm90.md`).
