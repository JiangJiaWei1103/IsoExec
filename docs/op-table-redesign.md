# OpTable redesign

Proposal against `aac1f3a`; no runtime changes are implemented. Companion to [model-module-refactor.md](model-module-refactor.md) and [contract-redesign.md](contract-redesign.md). This note separates the operation interface from the internal machinery used to select implementations.

**Recommendation: expose direct module/function calls, and keep OpTable private during the first migration.** Populate it automatically from local implementation definitions so contributors stop wiring host tables. Deleting it immediately would require migrating useful checks and override paths without further simplifying model authoring. Remove it later if it becomes only a redundant copy of module-owned implementation choices. Do not preserve a second description of model execution just to keep the table. The table-free alternative below is a concrete option, not a prerequisite for the model refactor.

The usability criterion is concrete: a model author imports shared components and writes forward; an ordinary operation author implements its callable, derivative, and tests locally. Neither edits trainer, inference, and reference binding tables. Removing the table does not remove PyTorch custom-op registration, hardware qualification, or backend resource integration.

**What the current table does.** [OpTable and OpBinding](../isoexec/core/bindings.py) map operation IDs to callables and carry implementation IDs, numerical pins, and fused-stage ownership through `subsumes`. Modules resolve those callables during binding. [Execution checks](../isoexec/checks/execution.py) combine the bindings with the [operation registry](../isoexec/core/registry_build.py); the table is not the registry itself.

Today a change may touch the region-ID list, local declarations, architecture routes, trainer bindings, reference bindings, and engine overrides. The problem is duplicated authoring across these locations. The table does not itself implement autograd, parameter sharding, cache allocation, or distributed optimization, although it currently connects some of their callables and exposes facts consumed by checks.

| Choice | Benefit | Cost | Position |
| --- | --- | --- | --- |
| Keep handwritten host tables | Lowest immediate migration cost | Repeats wiring; model execution choices remain distributed across hosts | Transitional only |
| Generate an internal table from local definitions | Reuses lookup, diagnostics, and test overrides | Needs discovery/resolution machinery; risks another mandatory catalog | Recommended first migration, entirely internal |
| Direct modules/functions with local implementation selection, no OpTable | Ordinary Python calls; dependencies live with their component | Must relocate validation, diagnostics, and test injection before deletion | Viable later simplification if the table is redundant |

The direct-call option still needs dispatch when hardware or supported execution modes differ. Keep that selection inside the relevant operation package, resolve it during setup where possible, and retain the actual selected implementation/settings for validation. A local architecture-to-provider mapping is sufficient where it solves the problem; a universal registration framework is not required. Do not add a global catalog merely to list every imported helper.

**Removing OpTable does not mean every operation becomes an `nn.Module`.** Use a module when the component owns parameters, buffers, configuration, submodules, or useful wrapping boundaries. Use a function for tensor computation with explicit inputs. A module may call several functions, and a function may invoke a registered CUDA/Triton operation.

| Component | Natural public form |
| --- | --- |
| Full DSA attention component, with projections and indexer | `DSA(nn.Module)` |
| Learned indexer or projection | `nn.Module` |
| Sparse attention kernel receiving Q/K/V and selected indices | Function / PyTorch custom op |
| SiLU multiplication, RoPE application, tensor reduction | Function; optional module wrapper where useful |
| Request cache allocation and token-to-page translation | Runtime adapter support |

For example, a model could use DSA as follows. This is an illustrative proposed API, not an implemented DSA architecture:

```python
from torch import nn
from isoexec.common import DSA


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = DSA(config)

    def forward(self, hidden, seq):
        return self.attention(hidden, seq)
```

Internally, DSA composes its projections, indexer, sparse attention computation, and output projection according to the model's actual architecture. Its low-level numerical calls have explicit tensor inputs, including trainable weights where applicable. Runtime objects do not become kernel arguments: the adapter exposes supported sequence/cache views, and the stateful component translates those into kernel inputs.

```mermaid
flowchart TD
    M[Model forward] --> D[DSA module]
    D --> P[Projection and indexer modules]
    P --> O[Sparse attention function]
    O --> K[Qualified forward kernel]
    R[Runtime adapter] --> S[Sequence metadata and cache views]
    S --> D
    A[PyTorch autograd] --> B[Registered backward rule]
    B --> G[Backward kernel or explicit torch derivative]
```

DSA being an `nn.Module` does not automatically provide cache semantics, TP/EP support, or gradients through an indexer. Integer selection indices are not ordinary differentiable inputs; any intended indexer training objective and gradients must be implemented explicitly. Required auxiliary losses must reach the trainer. Once those capabilities are implemented in the shared component and affected adapters, other models can reuse DSA without repeating that work.

**Which registration remains?** These mechanisms have different purposes:

| Mechanism | With direct operation calls |
| --- | --- |
| Handwritten `OpTable` entries and duplicate region allowlist | Removed after migration |
| Global IsoExec operation catalog | Not required merely to call an imported function; retain only if a concrete internal consumer needs it |
| Local hardware/settings declarations | Remain where they express facts required for qualification; keep beside the implementation, with no mandatory separate `_register.py` file |
| PyTorch custom-op schema, mutation, fake/meta, and autograd integration | Remain for kernels using that interface |
| PyTorch parameter/submodule registration | Normal `nn.Parameter` and `self.child = module` behavior; no separate model-author manifest |
| Model resolution | Still maps checkpoint architecture to the family's model and weight loader; unrelated to OpTable |

A custom kernel can use `torch.library` registration or an existing valid `autograd.Function` wrapper. Not every ordinary torch composition requires an opaque custom-op boundary. Do not wrap an existing autograd-aware callable in a new opaque op and assume its derivative transfers automatically. Native extension build/binding work also remains necessary where applicable.

**Backward works independently of the table.** The operation defines its derivative once. PyTorch autograd invokes it under eager training, Megatron, FSDP, or FSDP2. Backend adapters coordinate storage, gradient accumulation, DP synchronization, loss scaling, and optimizer execution. Shared distributed components own TP/EP derivative communication.

| Forward / derivative implementation | Training behavior |
| --- | --- |
| Differentiable torch composition | Autograd differentiates the recorded operations |
| Custom forward plus custom backward kernel | An autograd rule calls the backward kernel |
| Custom forward plus an explicit torch derivative or reference recomputation | That authored derivative runs; an optimized backward kernel is optional |
| Opaque custom forward without a derivative | Unsupported for training through that operation; no automatic eager fallback |

For `torch.library` custom ops, use `register_autograd` and `setup_context`; expose a custom backward kernel as a torch-understood operation too. Preserve existing `autograd.Function` paths where appropriate. See the [PyTorch registration API](https://docs.pytorch.org/docs/2.11/library.html#torch.library.register_autograd) and the existing [linear backward](../isoexec/runtimes/eager/host.py) and [GDN backward](../isoexec/ops/gdn/gdn_sm90/integration.py).

Return gradients for explicit tensor inputs through autograd rather than writing framework gradient buffers directly. Save needed tensors through the supported autograd context. FSDP kernels must consume live gathered parameters, enter wrapped modules through `module(...)`, and avoid retaining or repointing transient parameter storage. Megatron DDP can also change parameter storage during setup. A backward that passes a local numerical test still needs checkpointing and distributed-storage qualification. The detailed [backend requirements](model-module-refactor.md) remain unchanged by deleting the table.

**Where the table's responsibilities go.** Deletion is safe only after consumers have replacements:

| Existing responsibility | Direct-call replacement |
| --- | --- |
| Callable lookup | Explicit imports and component-owned provider selection |
| Missing/unsupported implementation diagnostics | Operation-local checks naming the component, device, dtype, and unsupported setting |
| Numerical pins and selected implementation identity | Inspect actual selected provider and effective component settings; compare still-variable semantic choices |
| Fused-stage ownership | One component owns the fused computation and its control flow; no host reconstructs its sub-stages |
| Reference/test injection | Op-local reference callables and explicit test substitution at the component/provider boundary |
| TP/EP bindings | Shared placement and distributed components with local partition/reduction semantics |
| Cache-dependent engine bindings | Existing adapter capabilities supplying resource views; operation-local numerical implementation |
| Execution diagnostics | A read-only report derived from built modules and actual resolved providers, if needed; not an author-written execution manifest |

Reading `named_modules()` is not proof of executed control flow: it misses arbitrary functional calls and does not establish which branch ran. Any diagnostic report must state its scope. Preserve runtime checks and execution tests for paths that cannot be established from construction alone. Test overrides must identify what actually runs and must not become implicit production fallbacks.

**Zero-KL checks are independent of the container.** Keep effective runtime model configuration hashing, actual provider/settings compatibility checks wherever selection still varies, implementation/build compatibility, verified complete and versioned weight updates, and exact finite same-policy trainer/rollout scoring before policy updates. A configuration hash alone cannot detect a wrong kernel or arbitrary incorrect forward wiring.

Training, no-grad scoring, checkpoint recomputation, prefill, and decode must preserve the qualified forward arithmetic. Different memory layouts may require different kernel entry points; giving them one Python name does not establish equivalence. Remove legacy execution hashes, pin checks, or fusion bookkeeping only after the protected choices disappear or equivalent checks replace them. A missing backward must never cause the forward to switch silently to torch. Backward reference arithmetic is allowed when explicitly implemented and validated; inference has no backward to compare.

**Bringup and migration.** First make the table private and generated, with ordinary public module/function calls. Evaluate it using the acceptance checks below. If removing it then reduces internal duplication, use this bounded deletion sequence:

1. Prove the direct-call path with an existing stateless operation, preserving its derivative, hardware refusals, numerical settings, and reference tests. Keep the legacy table bridge for unmigrated consumers.
2. Move shared modules to that callable. Eliminate repeated trainer/engine/reference entries for the migrated operation. Adapt sharding and tests that currently inject bindings.
3. Migrate a stateful component such as attention or GDN, retaining engine cache integration and validating real prefill/decode/recompute behavior. This is the test of resource boundaries, not merely import syntax.
4. Replace execution-check consumers with checks of the actual constructed and resolved implementation. Remove dead region IDs, subsumption declarations, table-only fixtures, and table construction only after all callers migrate.

Acceptance requires adding a model using existing components with only its folder and resolution entry; adding a stateless op with only its local implementation, normal export, derivative/tests, and consuming component; and reusing an implemented stateful capability without new per-model adapter wiring. A new cache lifecycle can still require adapter or upstream engine work. A new GPU architecture still needs kernel and end-to-end platform qualification.

The shared test harness must cover missing derivatives, incorrect gradients, unsupported providers, one-bit scoring mismatches, checkpoint recomputation, FSDP resharding, optimizer steps, and subsequent trainer-to-engine weight updates. Preserve existing unsupported topology refusals. This note proposes an internal simplification, not new hardware, DSA, or parallelism support.
