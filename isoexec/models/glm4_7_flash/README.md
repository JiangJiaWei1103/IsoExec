# GLM-4.7-Flash decoder bringup

Validation scripts referenced below are preserved on the `debug` branch.

The importer owns the released `zai-org/GLM-4.7-Flash` decoder: 47 layers,
2048 hidden width, 20 MLA heads, query rank 768, KV rank 512, nonrotary/rotary
head widths 192/64, and value width 256. Layer zero is dense; the remaining
layers route to four of 64 experts using sigmoid scores plus the checkpoint's
selection bias. Selected unbiased scores renormalize and scale by 1.8. The
always-active shared expert has no sigmoid gate. Norm weights use ordinary RMS.
The released config omits `rope_interleave`, whose native default is **true**.
The importer records `MLA.rope_style="interleaved"`; the MLA module gathers even
and odd projected rotary lanes into NeoX coordinates before applying RoPE to
both queries and cached keys. Assuming false produces incoherent real-model
generation despite exact agreement between IsoExec hosts. An exact projected
lane-order regression covers the omitted field and both explicit values.
Latent norms use the checkpoint's RMS epsilon, 1e-5, matching native vLLM.
Transformers 5.8 omits epsilon when constructing its latent norms and therefore
uses its 1e-6 default there; the HF tolerance gate is an architectural comparison,
not an assertion of identical native-HF normalization arithmetic.

All 9491 decoder tensors map to the downloaded checkpoint. The 212 known
auxiliary MTP tensors are excluded explicitly; this is a decoder-only contract.
Unknown architectural keys and checkpoint tensors refuse. Download and verify
the pinned 48-shard checkpoint with `tools/validation/download_glm.py` after
building and sourcing the shared runtime environment. Large files go under
`/mnt/local_store`, never the source workspace.

`ops/mla/absorbed.py` recovers the absorbed algebra and page alignment from
SkyRL-ZeroKL commit `628b322d3ab88a0f9e833e322907d4af3f3a7d67`. Its query absorption
and output projection explicitly use the owned batch-invariant BMM. The
attention binding is released FA3 with `num_splits=1` and a shared 576-wide
latent cache. Backward differentiates the equivalent unabsorbed expression;
it does not promise bit-identical gradients. The backward uses `aten.bmm`
directly so the installed Python `torch.bmm` override cannot detach its graph.

FA3 may read padded values even after masking their attention probability.
Padding must remain finite; the trainer initializes it to zero. Finite poison
is invariant, whereas NaN padding can contaminate output through zero times NaN.

Fresh validation artifacts are under `/mnt/local_store/isoexec-bringup/glm`:

Receipts predating the rotary-default correction establish arithmetic
consistency only; their shared incorrect rotary layout did not establish
released-model semantic fidelity. Post-correction generation and host gates
must be used for model qualification.

- `corrected-semantic-generation.json`: real TP1 IsoExec greedy generation
  coherently computes Natalia's April/May total as 72, after the original layout
  produced incoherent responses. Native HF independently produces `#### 72`.
- `corrected-hf-fidelity.json`: teacher forcing the native HF response through
  the corrected real IsoExec model gives 486/490 identical argmax tokens;
  selected-token logprob mean absolute error is 0.01803 (maximum 0.63090).
  This measures native-model fidelity, separate from the exact cross-host
  contract. Both source score arrays and prompt/generated IDs are retained.
- `rotary-cpu.log`: 21 model tests pass, including exact projected rotary-lane
  regressions for omitted, true and false `rope_interleave`.
- `sglang-real-tp2-long-rotary-corrected/gate.json`: corrected real TP2 SGLang
  passes 512-token GSM8K prompts with 128 generated tokens, exact batch/solo
  scores, exact independent TP1 trainer prefill/decode scores, temperature 0.7,
  and live graph replay (75.8 seconds). The qualified rows are exported in
  `sglang-long-reference-rotary-corrected.json`.

- `logs/mla-fa3-r2.log`: 22 GPU tests pass, including exact FA3 prefill/decode,
  chunk, batch composition, finite padding and standalone/vLLM provider equality
  at 5 and 20 heads. Six-operand gradient accuracy is checked against FP64.
- `logs/model-hf.log`: 12 CPU tests pass, including strict config/weight mapping,
  routing correction-bias semantics, tiny decoder forward/backward, and native
  Transformers GLM logits within 2% relative L2 with identical greedy IDs.
- `real-gate-r3.json`: all-layer real-checkpoint batch invariance is exact;
  real dense and first MoE layer backward has 12 and 205 finite gradient tensors.
  This is not full-model optimizer/RL certification.
- `vllm-eager.json`: the real checkpoint generates identical IDs and logprobs
  for two prompts run together and individually. A separate trainer process
  reproduces all six generated-token logprobs bit for bit. The engine stores
  one 576-wide bf16 latent per token per layer; it does not decompress its cache.
- `logs/mla-graph.log`: both 5-head and 20-head primitive graph gates pass,
  including replay after input/cache mutation and a zero-length padding lane.
- `vllm-graphs.json`: the real model executes six CUDA graph replays across two
  graph sizes. Generated IDs and scores match the eager gate exactly; batch
  composition remains invariant. `vllm-tiny-graphs.json` independently passes
  the graph-to-trainer score gate on a two-layer checkpoint with real MLA widths.
- `sglang-eager-r3/gate.json`: the real model passes SGLang prefill/decode score
  equality with the trainer, batch invariance, and temperature-0.7 sampling.
- `sglang-tiny-graph/gate.json`: SGLang captures four graphs and passes sampled
  and trainer score equality before and after a changed policy update.
- `vllm-sleep.json`: the real checkpoint passes level-1 sleep, staged weights/KV
  wake, and a complete 9491-tensor changed-policy update. Fourteen graph replays
  cover two batch sizes. A fresh trainer reproduces all six changed-policy
  generated-token logprobs bit for bit. Sleep releases 56.3 GiB, leaving 1.49 GiB
  resident.
- `logs/packed-materialize-cpu.log`: 23 tests pass, including complete logical
  weight updates into fixed packed storage and existing alias-invalidation tests.
- `logs/mla-lifecycle-cpu.log`: four tests pass for KV wake reset, exact packed
  weight views, and refusal of unqualified level-2 MLA sleep.
- `vllm-tp2.json`: both real TP2 workers replay six decode graphs across two
  sizes. Generated IDs and all six logprobs equal the TP1 engine/trainer gate.
  Explicit API registration exports a worker bootstrap marker, so spawned workers
  register the model and loader without requiring the legacy SkyRL job flag.
- `tp2-backward.json`: actual TP2/ETP2 trainer shards hold ten MLA heads each,
  reproduce the engine scores, and backpropagate a packed four-token NLL through
  all 47 layers. Every one of 9445 trainable tensors has a finite gradient on each
  rank; peak memory is 61.15 GB per GPU. This gate does not allocate optimizer state.
- `sglang-real-sleep/gate.json`: real 47-layer TP1 SGLang passes all eight gate
  sections, including decode graph replay, sampled temperature-0.7 scores,
  all-9491-tensor weight transfer, changed-policy prefill/decode scores against an
  independent trainer, and staged weights/KV sleep and wake. Both test prompts
  change generated IDs and logprobs after the policy update. The native wake hook
  resets finite padding in all 47 latent caches. Static model buffers are copied
  to CPU before sleep, retaining zero CUDA bytes in the snapshot. Context length
  is 128; this receipt does not qualify the native TP4/EP8 optimizer/RL run.
- `native-memory-estimate.json`: schema-derived TP4/EP8 on eight GPUs requires
  approximately 65.4 GiB per rank for model weights, full FP32 gradient buffers,
  and distributed FP32 master/Adam state, before activations or runtime overhead.
  TP4/EP1 already exceeds 80 GiB. The intended native run uses GPU Adam, small
  microbatches, recomputation, and parameter/optimizer offload between phases.
- `sglang-real-tp2/gate.json`: the full real-model graph, changed-policy transfer,
  independent-reference and staged weights/KV sleep gate also passes at TP2.
- `sglang-real-tp2-long/gate.json`: two recorded 512-token GSM8K chats and 128
  generated tokens per chat match an independent TP1 trainer exactly, both for
  greedy temperature-1 scores and sampled temperature-0.7 scores. Batch, reversed
  batch and solo execution are exact; 635 decode graph replays cover batch sizes
  1 and 2. `sglang-long-reference.json` carries the qualified token/score rows.
  This gate exposed a shared engine MoE combine bug: large PIK reductions return
  borrowed output storage, and the shared expert's reduction overwrote routed
  rows before their k-sum. Consuming that k-sum before the shared reduction fixes
  the lifetime without changing FP32 arithmetic. Gated and ungated CPU regressions
  reproduce the overwrite and verify the corrected result.

Runtime cache transport and lifecycle certificates are tracked separately.
The vLLM MLA transport supports eager and uniform decode graphs, with finite
cache padding initialized during eager warmup. Its KV wake seam resets discarded
pages before replay. GLM engine expert tensors are allocated directly as views
of final packed buffers before checkpoint loading. Lazy packing left the native
sleep allocator's former per-parameter segments mapped and exhausted an 80-GB
GPU; direct allocation eliminates that second copy.

These engine gates cover TP1 and TP2; level-1 vLLM sleep is qualified at TP1 and
SGLang MLA memory saver at TP1/TP2. SGLang prefix caching remains refused. Full
optimizer/RL execution and vLLM level-2 sleep require separate qualification.
