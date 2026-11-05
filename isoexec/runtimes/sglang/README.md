SGLang standalone host bringup
============================

The host owns model arithmetic through the common decoder and verified external
model classes. Ordinary attention uses native paged KV storage; GLM-4.7-Flash
uses a native shared-latent MLA pool (512 latent + 64 rotary BF16 elements per
token), page size 16, absorbed FA3 attention pinned to one split. The original
GLM architecture name remains a secondary HF metadata entry so SGLang allocates
that pool; the verified IsoExec class is first and owns execution.

Real GLM eager validation on H100, 2026-09-09, passed exact prefill/decode
engine-versus-independent-trainer logprobs, engine and trainer batch invariance,
and sampled temperature-0.7 scores. Receipt:
`/mnt/local_store/isoexec-bringup/glm/sglang-eager-r3/gate.json`.
Tiny GLM also passed four decode graph captures, batch and trainer score
equality, and a weight update that changes the policy while retaining captured
graphs (`/mnt/local_store/isoexec-bringup/glm/sglang-tiny-graph/gate.json`).
Prefix reuse and MLA memory-saver lifecycle remain refused pending their
dedicated engine gates. Latent KV padding is zeroed before first use;
masked NaN values cannot be treated as harmless padding by the attention kernel.

Sleep snapshots for IsoExec models are scoped in `memory.py`. SGLang's native
exporter clones registered buffers on their existing device, retaining the
large recurrent-state pools on GPU after the weights region sleeps. Our
exporter copies registered buffers synchronously to CPU; the native importer
restores their original allocations in place. Native non-IsoExec models retain
the original exporter. CPU snapshot/restore tests and a 64-MiB CUDA test prove
independent snapshots, zero retained CUDA snapshot bytes, and restoration of
the values read by an existing captured graph.

The tiny hybrid Qwen3.5 live engine gate also passed four decode graph captures,
18 replays, a weight update that changes policy outputs, and a full
release/resume(weights) plus resynchronization cycle with exact scores. It
offloaded 28,562,796 static-buffer bytes to CPU. Receipt:
`/mnt/local_store/isoexec-bringup/mimo/sglang-hybrid-sleep/gate.json`.

The model tier
--------------

This host serves both model tiers. The incumbent is `common.Stack` built from a
`ModelConfig` and an `OpTable`, and it is what every deployment gets. A
deployment that names a model folder in the `isoexec_component_model`
json-model-override key (`entry.COMPONENT_MODEL_KEY`, which
`api.register("sglang", component_model=...)` writes) gets an `isoexec.nn`
component model instead: sharded and placed by `parallel.shard_component`,
bound through `EngineSurface.rows`, and reported under `describe()["model_tier"]`.

No fleet default moves. `models/v1/registry.py` still routes a checkpoint to the
incumbent folder, and a checkpoint with latent-attention (MLA) rows is refused on
the component tier by name: the engine's component row adapter builds a row for an
`isoexec.nn` `Attention` and for a `GDN`, and a latent-attention row is neither, so
there is no row to attach a cache-bearing core to. MLA therefore stays on the Stack
tier on this host (`mla.py`, `LatentSGLangBinding`, `attention.core.mla`,
`norms.mla`), exactly as it does on the vLLM host.

The engine surface (`EngineSurface`, `EngineRow`, `GdnLive`) is read from
`runtimes/engine_surface.py`. It was first written as `runtimes/vllm/surface.py`
and moved to that host-neutral home once this host became its second reader.

What is proven, and what is not
-------------------------------

`sglang` is not installed in any venv on this node, so the component tier here is
proven as far as a process without it can go, and no further:

* PROVEN (`tests/test_nn_engine_tier_cpu.py`, CPU, real resolutions): a component
  trainer and this host's component engine resolve the same 25 ops with no op on
  one side only, differing in exactly `attention.core.gqa` and
  `logprobs.lm_head_slice` -- the two members of their twin classes that say which
  cache and which rows; the inventory equals `sub_tensor_table` row for row; no
  slot is left waiting on a verb; every attached core names `runtimes.sglang`;
  ownership does not leak between rows; and this host's composition subtracts to
  EMPTY against the vLLM host's.
* PROVEN (same file): SGLang's weight-sync receive path (`sync.receiver.WeightUpdate`,
  both layouts) reads a component tree, which is the one part of this port that is
  not shared with the vLLM host.
* NOT PROVEN HERE: bitwise logprobs against a live trainer, the KV write seam, the
  cpr pools on device, capture, and release/resume. Those need a live SGLang worker
  and are what a gate on this host must still take.
