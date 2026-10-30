# IsoExec

IsoExec runs one numerical model in training and rollout hosts. It owns the
operator bindings, model layout, logical weight names, and checks that compare
the two sides. Frameworks retain their training loop, optimizer, data pipeline,
and inference transport.

IsoExec was extracted from SkyRL-IsoExec `6ae8530`. The
[extraction manifest](docs/history/EXTRACTION.json) preserves the original source
files and hashes. [Current status](STATUS.md) records qualification and remaining
work, with links to dated validation reports.

## Model and operation architecture

A unified model composes `isoexec.nn` modules from one canonical model package.
During placement, a private `isoexec.ops.table.OpTable` resolves each component's
implementations. Forward and validation read the same immutable bindings, with
per-site numerical settings and explicit fused ownership. Engine adapters supply
runtime resources before validation.

See [how to support a new model](docs/support-new-model.md), [component setup](docs/nn-component-api.md),
[V2 design and native adapters](isoexec/model/v2/DESIGN.md), [private table](docs/op-table-redesign.md)
and [execution checks](docs/contract-redesign.md). Schema metadata remains in use
for published precision and installation coverage. The old interpreter and flat
table are test-only numerical parity oracles.

## Framework use

Install this package in every trainer and rollout worker environment, using the
certified runtime versions recorded in
[wheels.txt](isoexec/pinned-wheels/wheels.txt):

```sh
uv pip install --no-deps -e /path/to/IsoExec
```

The package's dependency minimums are installation requirements, not a claim of
numerical compatibility with every newer runtime. The deployment checks compare
the resolved runtime and kernel configuration on both sides.

For verl with SGLang, unseeded requests receive distinct deterministic sampling
streams derived from the rollout seed and request ID. Explicit request seeds are
preserved. Reusing one seed for every GRPO response would collapse within-prompt
reward variation and produce zero advantages.

CUTLASS DSL `4.7.1` comes from the SkyRL environment. Models whose bound norms
reach PyTorch's native RMSNorm reduction still require `4.5.2`; those models are
refused by `checks/toolchain.py::require_native_rmsnorm_toolchain` rather than
silently accepting different rounding.

The SkyRL environment uses Megatron Core revision
`d476c21be396dc666d2e04fa8c199c3851a1551f`, CUTLASS DSL libraries
`nvidia-cutlass-dsl-libs-cu13==4.7.1`, and vLLM `0.30.0`. The SGLang environment
uses source revision `0f18d389b46bdb8d8860481019f55b402ec65a06`. The GDN trainer
backward loads flash-linear-attention source revision
`ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0`; set
`ISOEXEC_FLA_SOURCE` to that checkout in the worker environment. These are
environment installation requirements, shared by all jobs using that environment.

The SkyRL environment installs NCCL **2.29.7**. The vLLM communicator adapter
supplies channel bounds to the original torch and PyNccl communicators through
their configuration APIs; the PyNccl boundary checks the exact public ABI before calling NCCL. vLLM's
batch-invariance hook preserves the job's inherited transport settings. IsoExec
removes process-wide algorithm and channel pins and applies bounds per communicator.

On the SkyRL integration branch, add one override to an existing Megatron/vLLM
training command:

```sh
trainer.enable_isoexec=true
```

On the verl integration branch, add:

```sh
actor_rollout_ref.model.enable_isoexec=true
```

The adapter reads the existing model, backend, topology, batch, and inference
settings. Unsupported models or execution settings raise a named error. The
flag requires a real policy forward and exact agreement with rollout logprobs
before the policy update. It does not admit a numerical tolerance or substitute
rollout scores for the comparison forward.

Verl retains its native reward, timing, throughput, and rollout-correction
metrics. Its `training/rollout_probs_diff_*` metrics compare probabilities.
IsoExec additionally logs `isoexec/logprob_max_abs` (zero after an exact check)
and `isoexec/verified_tokens` for every policy update.

Scores describe the full model distribution at the existing rollout temperature,
before sampling restrictions such as top-k or illegal-token masks. The verl vLLM
adapter preserves native tokenizer-tail and vision-placeholder exclusions when
sampling; those exclusions do not alter the independently checked score denominator.

Model import admits MiMo-7B-RL, GLM-4.7-Flash, Qwen3.5 dense and MoE, and
Qwen3.6-27B text architectures.
Admission of an architecture is distinct from certification of every checkpoint,
parallel configuration, and training feature. Consult the validation matrix in
[STATUS.md](STATUS.md) before a production run.

## Public API

```python
from isoexec import build, register, weights, load, names, handshake, check
```

Importing the package initializes no CUDA context and imports no training or
serving framework. Installation is explicit and happens in the worker process.

| Function | Purpose |
| --- | --- |
| `register(host, model=..., ...)` | Install the host; return required engine arguments. |
| `build(model, host=..., placement=..., ...)` | Build an eager, Megatron, FSDP, or FSDP2 trainer model. |
| `weights(model, dst=...)` | Stream logical tensors for a destination placement. |
| `load(model, tensors, layout="local", strict=True)` | Copy verified logical names into existing storage. |
| `names(model)` | Return the canonical names this rank emits. |
| `handshake(model)` | Describe the execution and weight state of this peer. |
| `check(model, peer)` | Refuse incompatible execution or weight state. |

`Placement` and `PlacementSpec` live in `isoexec.schema`. Framework adapters
derive a live placement from the framework's existing process groups. Engine
hosts construct their own model after the caller applies the arguments returned
by `register`.

`load(layout="full")` accepts full logical tensors and selects the local shard.
Unknown names, duplicates, wrong dtypes, and wrong shapes are errors even with
`strict=False`; that option only permits an incomplete bucket. Transports use
`isoexec.sync.receiver.WeightUpdate` to verify complete coverage and destination
bytes across buckets, then refresh derived layouts once. Generation stays paused
until verification completes.

FSDP exports borrow one unsharded storage group at a time. Consume each tensor
before advancing `weights()` and close the iterator if consumption stops early.
`load()` refuses FSDP storage hosts; restore their persistent shards through the
framework checkpoint path. The framework adapters manage these lifetimes for users.

The master environment switch is `ISOEXEC=1`; all IsoExec-specific settings
use the `ISOEXEC_` prefix. Earlier environment names are no longer accepted.
Framework adapters
resolve and forward these settings; enabling an integration does not require
users to assemble a second set of numerical or NCCL flags.

## Layout

`schema`, `models`, and `core` describe and execute the shared model. `ops` owns
the numerical kernels. `runtimes` connects them to each host. `sync` and `checks`
provide weight transport primitives and conformance checks. `integrations`
contains the framework adapters, keeping framework repository changes small.

Op families expose architecture-neutral APIs, such as `isoexec.ops.moe`.
Their device-specific implementations live underneath, such as
`isoexec/ops/moe/moe_sm90/`. The device map in `isoexec/ops/_dispatch.py` selects
the implementation and checks its declared hardware support. Additional
architectures require their own implementation and validation; unsupported
devices are refused.

Debug instrumentation, refusal replay tools and GPU validation launchers are
preserved on the `debug` branch. This branch retains production launchers and
ordinary numerical and regression tests. Logs, traces, checkpoints, build caches,
and environments belong outside the source tree.
