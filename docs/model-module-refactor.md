# Model modules refactor proposal

Design against `aac1f3a`. This is a proposal, with illustrative APIs; no runtime changes have been made.

The goal is to make adding a model feel like writing a small PyTorch model and a checkpoint mapping. Each model folder owns `model.py` with an `nn.Module` and `weights.py`. Remove the universal layer table and its architecture interpreter. One model implementation calls the same numerical operations in training and inference. Keep useful `OpTable` machinery internal while eliminating duplicated operation registration and simplifying the contract. Retain the runtime model configuration hash, verified weight updates, and exact trainer/rollout scoring checks. Ease of model and operation bringup, with preservation of the zero-KL guarantee, are acceptance criteria.

For a model composed of supported operations, its author should only need to:

1. Read and validate its configuration, reusing an existing importer where possible.
2. Compose shared modules in `model.py`.
3. Map checkpoint names and any packed tensors in `weights.py`.
4. Add one model-resolution entry and run the shared conformance tests with a tiny fixture.

No authored operation census, cache inventory, shard manifest, parameter-shape table, or host adapter should be required for that path. Existing shared modules supply this information automatically. Introducing a new numerical primitive still requires implementing and validating that primitive; replacing an IsoExec projection with an arbitrary `nn.Linear` does not automatically preserve IsoExec's numerical contract.

**Usability target: comparable to adding a native vLLM model.** The accepted target is familiar model code, shared components, checkpoint loading, one registration, and tests. vLLM's [model contribution guide](https://docs.vllm.ai/en/latest/contributing/model/basic/) follows that workflow and explicitly allows new attention mechanisms to require a new attention layer. IsoExec adds training and exact trainer/rollout qualification, but the shared harness should own those checks rather than requiring model authors to write contract manifests. A model using already supported components and placements must not require runtime adapter edits.

Generalize supported resource behavior; do not try to encode every future execution mechanism in `StateSpec`. It describes storage geometry and supported reuse semantics, not an executable scheduler. A sparse attention implementation that consumes existing cache views and sequence metadata may fit an existing boundary. One that needs new index caches, compressed history, eviction or prefix-resume rules may require a shared component, adapter support, and sometimes upstream engine changes. Sparse attention alone does not imply a scheduler rewrite. Once that capability exists, other models should reuse it without repeating the integration.

| Addition | Expected author work |
| --- | --- |
| Model using supported components | Model/config, weights, one resolution entry, conformance fixture |
| Numerical operation using existing resources | Local implementation and backward, one registration, tests, consuming component |
| New cache or distributed execution behavior | The above plus the missing runtime capability in affected adapters; upstream changes only where existing extension points are insufficient |

Training has a different boundary: ordinary full-sequence training generally has no serving-style persistent paged cache, but new operations still need correct backward, activation recomputation, packed-sequence behavior, and any required distributed communication. Megatron's [DSA configuration](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/apidocs/core/core.transformer.transformer_config.html) includes indexer settings and an auxiliary loss, illustrating work beyond declaring tensor storage. In IsoExec, Megatron should execute the shared model through the training adapter; a new supported composition must not require a second Megatron-native architecture. New communication or training lifecycle requirements may need adapter changes. Unsupported combinations refuse explicitly.

Do not block this refactor on a universal state/plugin framework. Keep a small shared boundary for capabilities already implemented, extend it when a concrete model needs more, and preserve the runtime configuration, weight, backward, and exact scoring checks described below.

```mermaid
flowchart LR
    C[Checkpoint config] --> M[model.py: ordinary module composition]
    W[weights.py: checkpoint mapping] --> L[Shared loader]
    M --> I[Automatic module inspection]
    I --> P[Shared placement and cache planning]
    P --> L
    L --> R[Runtime adapter]
    R --> F[Model forward]
    F --> O[Shared registered numerical operations]
    R --> S[Runtime tensors and cache state]
    S --> O
```

**What a model author writes.** Keep the folder layout familiar:

```text
models/
  mimo_7b/
    __init__.py
    model.py        # Model(nn.Module), composition and model-specific forward
    weights.py      # Checkpoint names, packing, conversions
    config.py       # Existing config importer; may be small or shared
    tests/
  glm4_7_flash/
    model.py
    weights.py
    ...
  qwen3_5_35b_a3b/
    model.py
    weights.py
    ...
  qwen3_5_9b/
    model.py
    weights.py
    ...
  qwen3_6_27b/
    model.py
    weights.py
    ...
```

Every supported folder exposes `Model` and its weight mapping. Related Qwen folders may share implementation and mapping helpers; each has an explicit entry point. Supported shared components supply the existing validated default precision policy automatically, including for a new family. Keep existing precision profiles as optional overrides. Additional profile or registration files are not mandatory for new models.

Use `Model(nn.Module)` as the author-facing entry point. The earlier `CausalLM` name described a proposed IsoExec helper, not a Transformers class; this proposal no longer requires or introduces that model base. Reuse embedding, decoder, head, scoring, and position helpers through composition. A standard decoder may use an optional `Decoder` component for its conventional execution loop, while a model with different wiring owns its complete forward.

This follows the inspected DeepSeek V4 implementations: [vLLM's NVIDIA model](https://github.com/vllm-project/vllm/blob/9a70c233cd5d3ef3b14d79c582a6f9ddfa03cf80/vllm/models/deepseek_v4/nvidia/model.py#L1920) combines `nn.Module` with runtime capability interfaces; [SGLang's model](https://github.com/sgl-project/sglang/blob/6fd98c98b95f12b8e88b07dfa917581936c87376/python/sglang/srt/models/deepseek_v4.py#L4842) inherits directly from `nn.Module`. Both compose a model-specific backbone and output-head machinery. Their `ForCausalLM` suffix names the task, not a common base class. IsoExec retains its own runtime adapters and numerical contract rather than inheriting these engine classes.

A conventional decoder's construction and forward can look like this:

```python
# Illustrative proposed API, not executable against the current tree.
from torch import nn
from isoexec.common import Attention, Decoder, DenseMLP, ResidualBlock


class Model(nn.Module):
    def __init__(self, config, *, device="meta"):
        super().__init__()
        layers = nn.ModuleList([
            ResidualBlock(
                mixer=Attention(
                    hidden=config.hidden_size,
                    heads=config.num_attention_heads,
                    kv_heads=config.num_key_value_heads,
                    head_dim=config.head_dim,
                    rope_theta=config.rope_theta,
                    qkv_bias=True, out_gate=None, qk_norm=None,
                    device=device,
                ),
                mlp=DenseMLP(
                    hidden=config.hidden_size,
                    intermediate=config.intermediate_size,
                    device=device,
                ),
                hidden=config.hidden_size, norm="rms",
                eps=config.rms_norm_eps, device=device,
            )
            for _ in range(config.num_hidden_layers)
        ])
        self.lm = Decoder(
            layers=layers, hidden=config.hidden_size, vocab=config.vocab_size,
            norm="rms", eps=config.rms_norm_eps, device=device,
        )

    def forward(self, inputs_embeds, seq):
        return self.lm(inputs_embeds, seq)

    def embed_input_ids(self, input_ids):
        return self.lm.embed_input_ids(input_ids)

    def compute_logits(self, hidden):
        return self.lm.compute_logits(hidden)
```

The same pattern permits a Qwen constructor to choose `GDN` or `Attention` with ordinary Python, or a GLM constructor to choose dense MLPs for its first blocks and MoE thereafter. `ResidualBlock` accepts actual modules. There is no global `build_mixer()` switch to extend. Module paths come from PyTorch registration; constructors do not require hand-authored namespaces or layer IDs.

Custom `forward()` remains Python. `Decoder` is an optional composed component, not the model interface or a universal architecture interpreter. Model authors may instead compose their own backbone and head; shared scoring and position helpers remain usable independently. Keep the runtime boundary small and structural (forward, embedding, logits, and optional stage support), without an inheritance requirement or mandatory Transformers `PreTrainedModel`/generation machinery. Runtime scheduling calls the model-owned execution path. A custom composition that cannot use the standard decoder pipeline split can initially run on supported non-pipeline hosts; pipeline support requires an explicit implementation and a named refusal until it exists. Neither inheritance nor use of a helper establishes correctness: independent reference fixtures and shared runtime conformance tests remain necessary.

**Keep weight authoring small.** Reuse the existing `DialectMap` and `PackingRecipe` vocabulary. Change `hf_dialect_map(cfg)` to consume the constructed model, so an ordinary loop over its decoder modules produces the mapping. Shared helpers can cover familiar HF attention and MLP naming conventions. A simple checkpoint only supplies renames; packing, value transforms, and exact known exclusions are optional extensions.

For a checkpoint using the shared HF decoder naming convention, the proposed second file can be:

```python
# Illustrative proposed helper; custom dialects supply their own rename pairs.
from isoexec.schema import DialectMap
from isoexec.models.dialect import hf_decoder_renames


def hf_dialect_map(model):
    return DialectMap(
        name="hf_example",
        renames=tuple(hf_decoder_renames(model)),
        recipes=(),
    )
```

The shared loader supplies strict key lookup and empty value transforms by default. New folders need not repeat `hf_key_to_logical()` or an empty `hf_value_transforms()` function. Unknown keys still fail unless the dialect explicitly identifies a known exclusion.

`weights.py` owns external names and byte conversions. The model's registered tensors provide logical names, shapes, and dtypes; shared numerical modules provide shard and tie semantics. Authors do not repeat those in a second table. Existing conversion behavior, including Qwen's fp32 subtraction before the bf16 norm-weight cast, must remain unchanged. Packing recipes must carry their grouping geometry so import and export do not look back into an architecture table.

**The internal change is larger than the author interface.** The following responsibilities move once, inside IsoExec:

| Responsibility | Current owner | Proposed owner |
| --- | --- | --- |
| Architecture and block selection | `ModelConfig.layers`, generic `Stack` / `Block` | Each `model.py`, composed from shared modules |
| Parameter shape and dtype | Global vocabulary derived from rows | Registered module tensors |
| Shard, expert, and tie semantics | Vocabulary plus row lookups in sharding | Shared modules and generic placement code |
| Numerical operations | Handwritten host `OpTable` bindings | Shared registered operations; any internal table is populated generically |
| Cache requirements | Folds over row kinds | Automatic inspection of shared stateful modules |
| HF names, packing, value conversions | Family `weights.py`, with row lookups | Family `weights.py`, using module facts |
| Checkpointing, storage, communication | Runtime hosts | Runtime hosts, using shared model hooks |
| Decoder execution order | `Stack` plus host-owned loops | Model forward, optionally delegating to a composed decoder helper |

This does not introduce an intermediate graph language or a replacement master description that constructs the model. Internal collectors produce only the metadata their consumers need. Model authors do not call these collectors or implement a large protocol. Shared components encapsulate numerical computation, state geometry, and sharding rules; a new component extends those rules locally.

**Keep useful `OpTable` machinery internal; remove duplicated authoring.** Deleting the table is not a goal. Its resolved callable lookup, missing-binding diagnostics, hardware validation, and reference/test injection can remain where they save work. Model authors call shared modules/operations normally and never construct or populate a table. PyTorch registration and an internal table can coexist: the table may hold a registered torch operation or an existing autograd-aware wrapper. It does not own backward or define model architecture.

The focused [OpTable redesign](op-table-redesign.md) compares keeping a generated internal table with removing it, describes the table-free DSA/module/function interface, and identifies the registration and safety responsibilities that remain. Its recommendation is to remove contributor wiring first and retire the internal container only if it becomes redundant.

Today an addition can involve `REGION_IDS`, an op's `_register.py`, family-discovery/architecture lists, trainer/reference bindings, and sometimes engine overrides. Not every operation requires every edit, but definitions and callables are separated enough to create unnecessary work. Replace that arrangement with one op-local registration source and a generic resolver:

1. Keep forward, backward, tests, and required registration in the operation's own package. Reuse existing `_register.py` declarations during migration; a new operation may keep its declaration beside the implementation instead of adding a separate file. Associate necessary metadata with a lazy callable/provider rather than introducing a new DSL. Ordinary torch composition needs no custom-op registration unless it needs a protected numerical boundary.
2. PyTorch owns custom-op schemas, fake/meta behavior, mutation declarations, and autograd registration. IsoExec reads that information where available; its local metadata adds only facts PyTorch does not express, such as qualified hardware and required numerical settings. Do not repeat the same schema or gradient declaration in an IsoExec table.
3. Use one deterministic, import-light discovery path for op packages. Derive valid operation IDs from their registrations instead of maintaining a separate closed `REGION_IDS` list. Loading metadata must not initialize CUDA or import every kernel implementation.
4. Populate any internal `OpTable` automatically from those definitions when shared components resolve their operations. Normal stateless operations have one shared binding for both runtimes. Keep qualified reference/test implementations beside the operation rather than requiring edits to a central reference table; no production fallback to a test reference is implicit.
5. Runtime adapters provide resources through existing interfaces. A new primitive with genuinely new cache or communication semantics may require adapter work, but that work implements the missing capability. A new activation, projection, or other stateless operation must not require handwritten entries in every runtime.

This leaves the operation author's workflow at: implement forward/backward, register once locally, test, and use it. A model composed of existing operations performs no operation registration. Existing numerical metadata validation can be reused internally; new ordinary operations need no host-specific manifests, per-op digest recipes, or duplicate table entries. Fusion is owned by the module/operator that performs it; a new fused primitive does not require every host to reconstruct its sub-stages. Resolve callables during setup where possible, so internal Python table lookups are not added to the numerical graph.

Runtime adapters provide tensors, sequence metadata, cache storage, and communication groups. Shared stateful modules unpack this context for numerical operations; arbitrary engine objects do not become custom-op arguments. Training, scoring, prefill, and decode use the shared numerical implementation. Different tensor layouts and schedules must preserve the established rounding and reduction order. Device-specific kernels remain shared operator implementations with their existing hardware qualification.

For example, attention owns its projection, normalization, RoPE, and attention computation. The engine provides paged cache data through its adapter. A TP linear module owns its deterministic reduction and receives the communication group. GDN owns the complete convolution/recurrence computation, so a host no longer declares which stages a selected kernel subsumes. Precision defaults and numerical constants live with the shared components; remaining configurable choices are explicit and checked.

The existing varlen/paged attention callables, GDN bindings, fused norms, and collective wrappers require a concrete convergence audit. Wrapping today's different host callables under one operator name does not establish a shared implementation. Until a path is unified and qualified, retain its existing compatibility checks on the legacy path. Unsupported forward execution must fail explicitly; no silent fallback to a framework operation. Compiler boundaries alone do not prove bitwise behavior: compiled execution remains disabled for an unqualified path.

**Backward belongs to operations, not the model class or `OpTable`.** A user writes ordinary forward composition; PyTorch autograd connects the gradient rules of its constituent operations when the training framework calls `loss.backward()`. Reusing a supported IsoExec component requires no model-specific backward declaration.

| Operation implementation | Gradient calculation |
| --- | --- |
| Ordinary composition of differentiable torch operations | Autograd differentiates the recorded composition |
| Custom kernel with a custom backward kernel | Its registered autograd rule invokes that backward kernel |
| Custom kernel without an optimized backward kernel | An explicitly supplied derivative can use ordinary torch operations or a validated reference recomputation |
| Opaque custom kernel without any gradient rule | Unsupported on a differentiable training path; fail rather than detach, return fabricated zero gradients, or silently change forward |

For opaque operations exposed through the PyTorch custom-op API, register gradient rules through `torch.library.register_autograd`, saving required tensors with `setup_context`. A custom backward kernel is exposed as a registered operation too; the backward formula composes torch-understood operations. Internal forward intermediates must be exposed as auxiliary outputs or deliberately recomputed when needed. Fake/meta registration describes tensor metadata and does not provide a gradient. Existing `autograd.Function` wrappers remain usable, but enclosing one in a newly opaque custom operator does not automatically transfer its gradient rule. An internal table simply retains the autograd-aware callable. See the [PyTorch autograd registration API](https://docs.pytorch.org/docs/2.11/library.html#torch.library.register_autograd).

Preserve existing backward implementations and restrictions: [trainer GEMM](../isoexec/runtimes/eager/host.py) explicitly computes input/weight gradients with torch GEMMs; [SM90 GDN](../isoexec/ops/gdn/gdn_sm90/integration.py) uses FLA's chunked backward; [SM90 experts](../isoexec/ops/moe/moe_sm90/integration.py) combine grouped GEMMs with a torch activation derivative; [QK-norm/RoPE](../isoexec/ops/rope/rope_sm90/ops.py) has a custom backward and an explicit reference fallback for declined backward shapes. These are authored derivative implementations, not gradients inferred from CUDA/Triton machine code. GDN and experts currently support first derivatives only; the refactor must not imply higher-order support.

The shared forward must return identical bits with gradients enabled, disabled, and during activation-checkpoint recomputation. Inference simply does not request gradients. Backward arithmetic is trainer-only and retains the existing gradient-correctness criteria; the zero-KL forward contract does not require bitwise backward agreement with an inference engine. A validated backward reference path is allowed without replacing the shared forward. Differentiable input/state semantics must be explicit; inference cache mutation must never silently cut a training graph.

Keep placement-aware gradients in shared distributed components. For example, the current [TP input copy](../isoexec/ops/collectives/tp_bytes.py) is identity in forward but sums input gradients across ranks in backward; replacing it with an ordinary identity would silently break training. Keep framework-owned optimizer and gradient-accumulation behavior.

Migration gates include operator registration checks, gradient comparison against reference/finite differences where numerically appropriate, distributed gradient checks, checkpointed versus ordinary training, and a real optimizer-step smoke test. Exercise every intended differentiable input/parameter path, including routing-probability gradients and tied weights; unused experts or deliberately frozen parameters are not required to receive gradients on every batch. A matching forward or a passing `opcheck` alone does not establish a correct derivative. Missing backward support and accidental graph breaks must be negative tests in the shared harness, with no additional per-model contract manifest.

**Backend requirements: one model, shared derivatives, runtime wrappers.** The family owns an ordinary `nn.Module`; each backend keeps one reusable adapter. Model authors do not implement five forward methods or backend-specific backward kernels. The module tree supplies parameters and buffers; shared components additionally supply numerical, placement, tie, and supported state semantics that cannot be inferred from tensor shapes alone.

| Backend | What its reusable adapter must provide |
| --- | --- |
| Megatron | A `MegatronModule` wrapper with config/model type, `set_input_tensor`, stage input/output conversion, embedding-tie hooks, and distributed checkpoint metadata. Megatron schedules, DDP, gradient buffers, and optimizer surround the shared model. Shared placement supplies TP/EP and gradient-reduction metadata. |
| Classic FSDP | FSDP wrappers around actual called modules; correct ownership of tied and mixed-dtype parameters; DP synchronization, optimizer setup after wrapping, and bounded weight export. Preserve canonical logical names despite wrapper prefixes. |
| FSDP2 | `fully_shard` on actual called modules over the DP mesh, with the optimizer built from the resulting parameters. Coordinate unshard/reshard, ignored-parameter synchronization, tied ownership, and weight export. Existing IsoExec TP slicing remains separate from FSDP's DP sharding. |
| vLLM | Engine construction/registration, embedding and hidden-state forward ABI, separate logits method, weight loading, early cache planning, and per-step sequence/cache views. Own graph/profile/padding and pause/wake integration. |
| SGLang | Engine construction/registration, `ForwardBatch` translation, request/token/state-pool bindings, and output adaptation through its logits processor, plus loading and graph/pause/wake lifecycle. |

These are substantially existing responsibilities, not a proposal to rebuild the engines. The [Megatron host](../isoexec/runtimes/megatron/host.py) already wraps IsoExec layers without using Megatron's GPTModel or attention implementation. The [vLLM](../isoexec/runtimes/vllm/wrapper.py) and [SGLang](../isoexec/runtimes/sglang/wrapper.py) forward methods already call the shared model; their layer/type loops mainly configure runtime bindings. The architecture-shaped execution loops to remove include Megatron's layer-span execution and the [sharded training host](../isoexec/runtimes/sharded.py), which currently rebuilds embedding/layers/norm/head execution from `Stack` fields.

The common kernel boundary is explicit tensor inputs, including trainable weights, with gradients returned to autograd. Save tensors needed for backward through `save_for_backward`/`setup_context`, not hidden raw pointers or detached parameter copies. Ordinary kernel backward must not write `.grad` or Megatron's `main_grad` directly: framework hooks own accumulation, DP reduction, and optimizer state. The current unfused Megatron accumulation path already accepts ordinary autograd gradients. TP/EP derivatives and required collectives remain in shared distributed components; FSDP does not infer them.

Parameter lifetime is the critical FSDP constraint. Execute wrapped components through `module(...)`; resolving a weight before entering its owning module or calling `.forward()` directly can bypass unsharding. Separate embedding/logits methods must enter their owning wrapped module, or use an appropriate registered FSDP2 forward-method boundary. Kernels consume the live tensors supplied after unsharding; persistent packed-weight caches must not retain, steal, or repoint temporary all-gather storage. Megatron DDP can also rebase parameter storage during installation. Shared packing helpers must respect each storage owner's lifetime and weight version. See [FSDP2's calling and parameter contract](https://docs.pytorch.org/docs/2.11/distributed.fsdp.fully_shard.html).

Prefer explicit local tensor computation after IsoExec placement and FSDP's DP unshard. A custom op on that path need not understand FSDP's persistent DTensor shards. An op deliberately consuming DTensor inputs or introducing new distributed layouts needs additional distributed support; registering its ordinary tensor backward does not supply this.

Use real forward-owning embedding, decoder, norm, and head components so generic wrapping and checkpointing can preserve model-owned execution. Shared helpers handle ordinary ties and grouping automatically. Custom forward wiring that crosses storage ownership boundaries, introduces auxiliary training losses, or passes extra state between pipeline stages may need an explicit capability extension. Do not silently drop auxiliary outputs or losses. Do not infer arbitrary pipeline partitions from module registration order: the standard decoder can provide stage splitting; other compositions require an explicit stage implementation. Current engine wrappers refuse PP, and existing host/topology restrictions remain until separately qualified.

In particular, current FSDP hosts support DP or DP+TP with EP/PP/CP fixed to one; checkpoint recomputation uses one storage group per region. Megatron currently requires packed microbatches of size one, does not support CP or virtual pipeline stages, and assumes registered trainable parameters participate in backward. Preserve its treatment of absent experts and nonexecuted auxiliary parameters until different participation is supported and tested. Preserve existing DP/TP gradient-finalization order and loss scaling. Logical export names and native framework checkpoint names are separate concerns: changed wrapper paths require checkpoint-compatibility tests or an explicit migration.

Qualification must exercise a real optimizer step under each admitted trainer: gradients reach the original logical parameters, recomputation preserves forward bits, storage is correctly reacquired after resharding, and tied/replicated gradients synchronize once with the existing scaling. Test trainer-to-engine weight transfer after that step and exact same-policy scoring. Automatic checks belong to the shared harness, with small model fixtures and op-local gradient tests as author inputs.

**Construction and execution.** Use one shared build path behind the existing `build` and `register` APIs:

```mermaid
flowchart TD
    A[Resolve folder and validated config] --> B[Construct Model on meta device]
    B --> C[Inspect modules and retain global tensor metadata]
    C --> D[Verify effective model config against intended config]
    D --> E[Apply PP / TP / EP layout on meta]
    E --> F[Allocate, load, and verify weights]
    F --> G[Attach runtime state and finalize packed views]
    G --> H[Validate actual local model and exchange runtime config hash]
    H --> J[Execute shared model; exact scoring before policy update]
```

Meta construction is an implementation detail of the shared builder. It allocates no weight storage, reads no checkpoint tensors, installs no kernels, and initializes no runtime or CUDA context. Model construction must not require a caller-authored `OpTable` or eager resolution of runtime resources. The shared builder resolves operations and attaches resources separately; executing without required resources fails clearly. Operator registration occurs through explicit worker initialization. Package imports remain lazy, and `schema/` remains independent of torch and serving frameworks. Shared modules use stable operator handles without importing kernel implementation modules or runtime packages; registration/providers remain in `ops/`, and an internal resolver may supply the handle.

A build without checkpoint weights may stop with allocated storage pending the first verified update; it is not ready to execute with uninitialized parameters. The diagram describes readiness after loading. Existing checkpoint validation and the verified update protocol apply at their respective loading boundaries.

Preserve a complete, deterministic global tensor inventory before pipeline slicing or expert pruning. Weight sync needs shapes, dtypes, and ordering even for experts absent from the local module tree. This is generated tensor metadata, not author-maintained architecture data. It must include explicit aliases and synced-buffer roles; a plain deduplicating `named_parameters()` walk is insufficient. Its shape metadata stays global even after local parameters are resized.

Cache planning also uses meta inspection because vLLM asks some cache questions before constructing a wrapper instance. Cache detached immutable inspection results per configuration/build identity, rather than rebuilding a full expert tree for every question or sharing a mutable meta model. Shared attention/GDN modules provide geometry; runtime adapters provide pools and cache access. Preserve uniform GDN geometry/chunk checks, RoPE consistency, global cache IDs, and the distinction between decoder and MTP state. A cached preflight result never substitutes for inspecting the model the engine actually constructs.

FSDP wraps the standard block boundaries and borrows storage as it does today. Megatron supplies pipeline inputs/outputs and recompute policy through the standard decoder hooks. Both execute the model's composition. One stage-selection result must drive both module retention and weight ownership, preserving global names. Engine adapters discover supported stateful modules instead of reaching through `lm.layers[i].mixer` and rediscovering architecture.

**Compatibility that the refactor must preserve.** Keep logical parameter names and deterministic emission order for existing models during this migration. Keep tied-weight ownership, global expert numbering, PP ownership, partial-bucket validation, and in-place weight updates. FSDP exports still borrow one storage group at a time. Refresh derived layouts only after complete update verification, before generation resumes.

Preserve existing MTP policy per family: Qwen retains its loadable MTP parameters without adding MTP execution; MiMo and GLM continue their current checkpoint exclusions. The refactor does not expand model or host feature support.

Replace the old config JSON format with versioned family configuration serialization. Config fields remain validated model inputs, without the universal `(mixer, mlp)` rows. Native family inputs such as attention intervals or explicit HF layer types can remain; only that family's constructor interprets them. Host consumers inspect the resulting modules.

**Simplify the contract to startup, weight updates, and measured execution.** Keep one small versioned handshake using the existing transport. It carries the runtime model config hash, implementation/build identity, required numerical environment/settings, placement, and applied weight version. The weight-update protocol carries its own verified checksums. Model authors define no contract files, per-op manifests, or fingerprint recipes; operation authors register necessary execution facts once with their implementation. Old and new handshake formats explicitly refuse to interoperate until a supported migration exists.

The focused [contract and hash redesign](contract-redesign.md) specifies retained and removable evidence, effective-model hash construction, author responsibilities, weight/version checks, and failure tests for the cutover.

| Current mechanism | Target |
| --- | --- |
| Runtime model config hash | Keep, strengthening its source to the actual runtime-constructed model |
| `execution_digest`, per-op digests, twin-class and subsumption comparison | Remove from the unified path after independent host implementation selection is eliminated |
| Per-region precision expansion for the execution table | Replace with shared component defaults and explicit effective numerical settings |
| Scoring digest and selectable scoring owner | Remove the digest; shared scoring owns the computation, and configurable temperature is compared directly |
| Engagement census and binding receipts | Remove once direct calls and local refusal replace interception and silent fallback; retain necessary checks while those paths exist |
| Weight checksums, coverage, and version | Keep at the transfer boundary, including verification of applied destination storage |
| Toolchain and numerical environment checks | Keep relevant validated versions/settings and build identity; no new per-op compatibility registry |
| Topology checks | Keep local support validation and sender/destination layout agreement; do not require equal trainer and rollout topology |
| Exact trainer/rollout logprob check | Keep as a mandatory integration check before the policy update |
| Import/layering and operator qualification tests | Keep in CI; no per-model runtime contract declarations |

Keeping an internal `OpTable` does not require keeping the old execution-contract format. Where implementation/provider selection or numerical settings still vary, validate the actual resolved handle and compare the necessary facts automatically within startup checks. Do not drop that protection until the choice is eliminated or covered by the replacement. A table entry is a setup record, not proof of execution; real-request parity tests still verify that adapters execute the intended operations. There is no second author-maintained description of those choices.

**Retain the runtime model config hash.** Its purpose is to detect an engine or adapter constructing a different model from the one requested. Hashing the original HF config, copying `model.cfg`, or forwarding the trainer's hash is insufficient. Each process generates its own canonical effective configuration from the model it actually builds:

1. Validate the intended family configuration from the checkpoint/job inputs. Inspect the full constructed meta model before sharding: module types/order, effective forward settings, logical tensor shapes/dtypes, and ties. Shared modules expose the facts they actually use, including attention geometry, bias/gates, norm epsilon/convention, RoPE, routing, and vocabulary behavior. Compare the effective facts with the intended configuration; two peers making the same detectable construction mistake must also fail.
2. Preserve that global record for PP/TP/EP planning. After engine adaptation, local allocation, and runtime resource attachment, verify the actual module attributes, tensor layout, cache geometry, and effective numerical settings against the placement projection of the record. The record is not trusted merely because it was correct before adapter processing.
3. Hash the canonical global effective model configuration only after these checks succeed, and compare peers' hashes. Host names, addresses, cache capacity, local shard sizes, and scheduling choices do not enter model identity. Their required geometry/ownership constraints are checked locally. Precision, normalization, or any other setting that changes the numerical model is never discarded as a host detail.
4. Rebuilding the model or changing semantic runtime settings invalidates readiness and requires validation again. On mismatch, report the differing fields using the canonical records. There is one derived record and hash, not a new architecture language or manually maintained layer table.

Use SHA-256 over versioned canonical JSON: expand effective defaults, sort mapping keys, preserve module/sequence order, normalize dtype/enum names, and reject nonfinite or unsupported values. Use canonical logical paths rather than runtime wrapper prefixes. Shared inspection and existing config validation perform this work; adding a model does not require a second specification generator.

The same global configuration must hash equally at different valid TP/EP/PP placements. Engine configuration values that the adapter reads are validated against their actual consumers; an engine-version change cannot be hidden by hashing an unchanged input object. Hashing still cannot prove correct Python wiring, kernel execution, cache contents, or full-distribution equality. Keep deployment build provenance, adapter qualification, and behavioral checks for those independent concerns.

**Zero-KL requirements remain strict.** Here zero KL refers to trainer/rollout agreement for the same policy, not the training objective's KL against a reference policy. No tolerance is introduced, and no runtime reports agreement by substituting rollout scores for an independent trainer forward.

- Startup fails on missing/mismatched configuration evidence, incompatible numerical settings or builds, unsupported topology, or an unqualified runtime path. Keep the existing supported-environment restrictions until replacement shared kernels have equivalent qualification.
- Weight updates retain canonical names, complete coverage across buckets including declared synced buffers, duplicate/unknown-name and shape/dtype refusals, destination-storage checks, strictly advancing versions within the run, and checksums against the sender's intended bytes. Checksums remain per destination layout: different shards are not required to have equal hashes. For full-logical input, verify the source stream and the selected local bytes separately. Preserve pause/wake ordering, applied-weight verification, and derived-layout refresh before publishing the new version and resuming generation. A failed update remains paused and cannot publish success.
- Rollout records identify the applied policy version. The trainer's verification forward uses that same version and aligned token IDs, positions, sequence boundaries, next-token targets, and valid response mask. Scoring uses the same temperature, temperature-division arithmetic, vocabulary trimming, and full-distribution denominator before sampling restrictions. Require finite, exactly equal logprobs for all compared valid tokens and a nonempty comparison; missing measurements or version ambiguity fail. This remains before the policy update on the existing integration path.
- Qualification covers training/scoring, prefill/decode, chunking, cache reuse, supported placements, and any admitted compilation mode. Exact equality on observed tokens is an execution check, not a mathematical proof over every possible input; shared arithmetic and numerical test batteries remain essential.

**Migration in reviewable steps.**

1. Simplify shared components: let residual blocks accept modules; extract reusable decoder/head/scoring helpers without introducing a required model base; move tensor/cache facts into shared components. Add meta inspection and the runtime effective-config hash with tests that deliberately corrupt adapter construction. Keep the old builder available for comparison.
2. Port MiMo first as the usability test. Its new module and weight mapping should be readable without understanding cache planners or collectives. Compare old/new names, dtypes, shapes, loaded bytes, forward, gradients, and logprobs on a tiny fixture.
3. Consolidate registration, lazy providers, and existing backward rules in each operation package. Generate internal bindings through one resolver and converge host-specific forward paths. Validate gradients, TP communication, checkpoint recomputation, and an optimizer step as well as exact forward parity. Connect runtime construction, planning, and sync; remove the hard `Stack` requirement and host-owned decoder loops. Preserve the public seven-function API; accepted config objects become family configs. Existing `table=` injection may remain as an expert/test facility where useful; ordinary authoring never requires it. Explicit overrides must validate and report their actual resolved numerical settings. Any temporary legacy-config or execution adapter is isolated and removed at the final cutover.
4. Port GLM, then Qwen MoE and its dense variants. Reuse shared Qwen components and weight helpers. Validate MLA, GDN, routing, grouped packing, aliases, and MTP policies. Compare old/new global inventories and placement plans before deleting the old generators.
5. After exact parity and failure-path tests pass for each migrated host/model, delete `ModelConfig.layers`, `Row`, row helpers, global mixer dispatch, row-based census/vocabulary/state logic, duplicate operation-ID/family lists, and handwritten ordinary host bindings. Retain `OpTable`/`OpBinding` or simplify them as private implementation details where useful. Remove execution/per-op/scoring hashes and obsolete runtime twin/subsumption/engagement machinery only under the contract cutover conditions above. Retain kernel tests and metadata still needed for hardware admission. Update handshakes, serialization, numerical defaults, shape census consumers, integration capability checks, docs, and fixtures. Do not leave a generated architecture layer table on the production path, and do not remove old protections before their replacement is demonstrated.

The dependency hotspots found during inspection are:

| Files | Required change |
| --- | --- |
| [models/__init__.py](../isoexec/models/__init__.py), [api.py](../isoexec/api.py) | Resolve a folder's config, `Model`, and weights together, lazily; one registration entry |
| [schema/model.py](../isoexec/schema/model.py), [schema/kinds.py](../isoexec/schema/kinds.py), [schema/digest.py](../isoexec/schema/digest.py) | Remove universal rows; retain reusable value types and version serialization |
| [common/stack.py](../isoexec/common/stack.py), [common/block.py](../isoexec/common/block.py), [common/vocabulary.py](../isoexec/common/vocabulary.py), [common/state.py](../isoexec/common/state.py) | Replace architecture interpretation with reusable modules and automatic inspection |
| [runtimes/parallel.py](../isoexec/runtimes/parallel.py), [sync/weights.py](../isoexec/sync/weights.py), [megatron/hf_export.py](../isoexec/runtimes/megatron/hf_export.py) | Consume global tensor metadata and self-contained packing recipes |
| [runtimes/sharded.py](../isoexec/runtimes/sharded.py), [megatron/host.py](../isoexec/runtimes/megatron/host.py), [common/host_protocol.py](../isoexec/common/host_protocol.py) | Use the shared model boundary and model-owned execution |
| [vllm/wrapper.py](../isoexec/runtimes/vllm/wrapper.py), [sglang/wrapper.py](../isoexec/runtimes/sglang/wrapper.py) | Inspect stateful modules; preserve early cache planning and late host bindings |
| [common/bindings.py](../isoexec/core/bindings.py), [core/registry.py](../isoexec/core/registry.py), [core/registry_build.py](../isoexec/core/registry_build.py), [ops/_dispatch.py](../isoexec/ops/_dispatch.py) | Generate any retained internal table from one op-local registration source; remove duplicate global IDs and ordinary host bindings |
| [checks/execution.py](../isoexec/checks/execution.py), [ops/reference.py](../isoexec/ops/reference.py) | Simplify execution checks under the cutover conditions; move reference registration beside its operation |
| [models/precision.py](../isoexec/models/precision.py), [checks/handshake.py](../isoexec/checks/handshake.py), [schema/digest.py](../isoexec/schema/digest.py) | Shared numerical defaults, actual runtime config hash, and small startup handshake |
| [checks/engagement.py](../isoexec/checks/engagement.py), [checks/weights.py](../isoexec/checks/weights.py), [sync/receiver.py](../isoexec/sync/receiver.py) | Replace obsolete fallback census with local refusals; preserve verified weight-update behavior |

Use existing weight, shard-name, receiver, checkpoint, host, import-boundary, and cross-host digest suites. Add focused coverage for global inventory equality across ranks, meta construction without runtime initialization, and model-owned forward under host checkpointing. The contract cutover specifically requires:

- Changing an actual engine module's head count, epsilon, RoPE, dtype, gate, or tie while leaving input config unchanged must fail. Include mutation after sharding/resource attachment, and the same incorrect construction on both peers. Legitimate placement and cache-capacity differences must still pass. Explicit versus omitted defaults and mapping-key order must canonicalize identically; incompatible record versions must refuse.
- Wrong/missing shared-op registration, adapter redirection to a framework implementation, unsupported fallback, and incompatible effective numerical settings must fail before accepting a run. Tests must exercise actual execution, not merely inspect an operator name.
- Corrupt, incomplete, duplicate, stale, wrong-dtype, wrong-shape, replaced-storage, and failed wake/reapply updates must not publish a usable version or resume generation.
- A one-bit logprob discrepancy, nonfinite score, empty/misaligned comparison, or mismatched policy version must refuse the policy update. Valid existing trainer/engine pairs retain exact agreement across their admitted runtime modes and placements, including non-unit temperature and packed next-token alignment.

GPU qualification must retain exact trainer/engine scoring agreement; passing CPU structure tests alone is not numerical qualification. Native operator registration tests validate schemas/autograd integration but do not replace bitwise numerical tests.

The final usability checks are concrete: add a small decoder using existing Attention/MLP components by changing only its model folder and one resolution entry; add a stateless operation with backward by changing its own package/tests, normal package discovery/export if needed, and its consuming module. Neither addition should require editing a global operation-ID enum, handwritten trainer/engine/reference tables, or contract manifests. New state/cache semantics may require real runtime implementation, but a supported stateless operation must reach both runtimes automatically. These checks decide whether an internal `OpTable` is helping: keeping it is acceptable; making contributors wire it repeatedly is not.
