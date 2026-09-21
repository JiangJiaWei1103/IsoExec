# SGLang GDN state factory mismatch

The current SM90 SGLang hybrid-model gate exposed an engine/trainer arithmetic mismatch:
SGLang advertised `gdn.core:cuda_recurrence_v1` but instantiated `CprGDN`. The trainer and
vLLM instantiate or execute the selected SM90 recurrence. The two state implementations
share an interface but do not have identical arithmetic. This was a missed SGLang migration,
not a change introduced by the current GEMM tuning work.

## Evidence before the fix

Receipt: `/mnt/local_store/isoexec-verl-megatron-sglang-20260921/preflight/gate/gate.json`.
The tiny hybrid MoE model has three GDN layers followed by one attention layer. Canonical,
permuted, and individually executed requests produced identical engine results, while
engine versus trainer scoring failed deterministically. Canonical prefill results were:

| Prompt length | First differing scored position | Differing / scored tokens | Maximum absolute logprob difference |
| --- | --- | --- | --- |
| 37 | 12 | 24 / 36 | 0.005173206329345703 |
| 64 | 1 | 62 / 63 | 0.07111024856567383 |
| 129 | 12 | 116 / 128 | 0.2216944694519043 |

All 16 decoded tokens differed for each of these requests. Full-tensor weight synchronization
passed, and engine outputs after synchronization and KV sleep/resume matched their own
baseline. Those checks establish transport consistency, not agreement between two arithmetic
implementations. The independent attention-only gate passed before this correction.

`SGLangGDNStateLayer._build_pool` called `build_cpr_gdn` unconditionally. That constructor
returns `CprGDN`; it does not dispatch internally. Meanwhile SGLang reuses vLLM's op table,
whose architecture binding retags `gdn.core` as `cuda_recurrence_v1`. The table therefore
described a different implementation from the actual SGLang state pool. Before correction,
the engine logged CPR pools with 11 registered buffers and 20,983,896 bytes per layer.

## Correction and compatibility

SGLang now uses the same architecture selection as vLLM: `build_sm90_gdn` when
`selected("gdn")` is active, otherwise the existing CPR factory. There is no model-specific
branch, precision relaxation, or tolerance change. The allocation log names the actual
state class.

`Sm90GDN` implements the existing prefill/decode, allocation callback, slot map, and lifecycle
interfaces. The shared boundary driver already filters pools with
`needs_boundary_resync=False` before accessing CPR entry or chunk buffers. Thus the SM90
pool does not perform CPR boundary resynchronization. Registered-buffer accounting and
release/resume ownership remain unchanged.

## Validation

- CPU pool and boundary-driver tests: **24 passed** in 10.61 seconds with GPUs hidden.
  The new regression executes the real factory with allocation constructors replaced by
  CPU stubs, covers both architecture selections, checks the SM90 implementation tag, and
  verifies live shape, dtype, parameter, capacity, and buffer bindings.
- CPU receipt:
  `/mnt/local_store/isoexec-verl-sglang-megatron-20260921/preflight/gdn-factory-tests.log`.
- The identical hybrid GPU gate passed after the correction (exit 0, 42 seconds).
  Every prompt and decode comparison had zero differing logprobs, including temperature
  0.7, batch composition, streaming weight updates, a perturbed policy, and weights/KV
  sleep and resume. The engine captured four CUDA graphs and prepared 105 graph replays.
  Allocation logs confirm actual `Sm90GDN` pools on all three GDN layers.
- GPU result: `/mnt/local_store/isoexec-verl-megatron-sglang-20260921/preflight/hybrid-fixed/gate.json`;
  reproduction and source hashes are in the adjacent `isolation-receipt.json`.
- The same full hybrid gate also passed at TP=4 against TP=1 eager scoring (exit 0,
  49.3 seconds), with zero differences through temperature, streaming updates, changed
  weights, graph replay, and weights/KV sleep and resume. This proves the previously
  missing SGLang TP=4 topology row; ten focused CPU topology tests also passed.
  Receipt: `/mnt/local_store/isoexec-verl-megatron-sglang-20260921/preflight/tp4/proof-receipt.json`.
  An earlier TP=4 attempt hit a Unix-socket path-length limit in its temporary directory;
  the successful rerun used a short external temporary path and identical numerical code.
- Full Qwen3.5-9B verl Megatron/SGLang IsoExec training subsequently passed five
  consecutive steps and exited with code 0. All **2,184,782** verified response tokens
  matched exactly; every step had finite nonzero gradients and zero sampled-probability
  differences. W&B run `8c389830ccfa` is finished with five matching history rows.
  See the [five-step report](2026-09-21-verl-sglang-megatron-5step.md) for configuration,
  timing, and receipts. The native comparison was cancelled; no matched performance
  comparison or prolonged-run stability is claimed.

This finding concerns the SGLang factory. It is not evidence that the historical vLLM rare
mismatch had the same cause; vLLM already selected the SM90 pool correctly.
