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
