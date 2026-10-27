# Unified Model V2 design

This document collects the V2 architecture, original eight-phase implementation
plan, source/capture/partition/storage/runtime/synchronization contracts, SkyRL
integration and checkpoint recipes. Model composition, `pipeline_layers()` usage,
and error corrections are explained in the [component API](../../../docs/nn-component-api.md).
Internal [Component extension contracts](#capture-component-registration),
[pipeline diagnostics and failure handling](#partition-diagnostics-and-failure-handling),
and [placement and operation binding](#preparation-component-binding) live here.

The execution path is authored `nn.Module` → `torch.export` and PyTorch
functionalization → IsoExec execution graph and partitioner → executable stage
modules → native Megatron/vLLM adapters. Export was selected because activation
`+=` must preserve later alias/view reads. Components and OpTable remain the
numerical owners; native runtimes retain layer assignment, scheduling,
communication and cache/storage ownership. V1 retains its existing import paths,
`EngineSurface` and execution route. Ordinary authors provide `config.py`,
`model.py` and `weight.py`; ambiguous logical-layer mapping requires an optional
model method, not another schema or stage-definition file.

## Phase map

| Phase | Design responsibility |
|---|---|
| [1: Source](#phase-1-source-and-v1-compatibility) | Three-file author API, JSON source descriptors and V1 compatibility |
| [2: Capture](#phase-2-export-capture) | Export, functionalization, abstract component outputs and input guards |
| [3: Partition](#phase-3-stage-partitioning) | Native logical-layer assignment, graph cuts and executable stage I/O |
| [4: Preparation](#phase-4-storage-and-placement) | Placement, generic sharding, local storage and checkpoint materialization |
| [5: Runtime](#phase-5-native-runtime-adapters) | Layout analysis/lowering and real Megatron/vLLM stage execution |
| [6: Synchronization](#phase-6-ownership-and-synchronization) | Canonical ownership, gradients, optimizer and weight-update lifecycle |
| [7: Integration](#phase-7-skyrl-and-model-package-integration) | SkyRL source/placement configuration and built-in model packages |
| [8: Qualification](#phase-8-native-qualification-and-limits) | Real W0/update/W1 lifecycle, negative controls and independent evidence |

The [architecture decisions and phase history](#architecture-decisions-and-phase-history)
retain the earlier alternatives, component precision/input decisions and phase
corrections. Dated source/CPU-only milestone descriptions remain historical;
the qualification section below defines the completed native scope. Frontier
architecture surveys are retained as design background, not new model support
or newly verified factual claims.


<a id="phase-1-source-and-v1-compatibility"></a>

## Phase 1: source and V1 compatibility


This implementation provides an importable model source, explicit construction
routing, local `torch.export` capture, logical-layer mapping and executable stage
extraction from native assignments, generic placement and HF/local checkpoint
loading. Phase 5 now connects generated programs to Megatron and vLLM adapters.
See [stage extraction](#phase-3-stage-partitioning), [storage preparation](#phase-4-storage-and-placement) and
[native dataflow adapters](#phase-5-native-runtime-adapters). The completed native scope is recorded in [Phase 8](#phase-8-native-qualification-and-limits).

Phase 5 cleanup separates backend-neutral provenance, rule-based pure analysis,
an immutable LoweringPlan and mechanical rewriting from runtime admission.
Native pre-instance queries share bounded immutable facts; executable capture
remains worker-local. Packing lifecycle uses existing architecture facades and
initial admission occurs once after host setup. The three-file author API and
original eight phases are unchanged.

Export plus PyTorch functionalization replaces symbolic FX **because activation
`+=` and subsequent alias/view reads must preserve their semantics**. Original
components and OpTable calls remain the execution owners; there are no
model-family mutation rewrites or symbolic-trace fallback. FX GraphModules are
internal executable artifacts. Phase 1 JSON source transport stays unchanged.

Component output metadata now follows existing forward composition with OP-owned
abstract bindings. V2 MoE returns the original hidden-state input dtype after the
complete combine; unprepared V1 behavior is preserved. See [capture](#phase-2-export-capture) for the
preparation contract and native qualification limits.

The original eight-phase plan remains in effect, with one whole phase per review.
All Python files in this PR, including earlier phase work, are covered by the
repository `basedpyright` standard gate. See [graph capture](#phase-2-export-capture) for the
actual example-input API, supported envelope and diagnostics, and
[pipeline_layers()](../../../docs/nn-component-api.md#pipeline-layer-mapping) for the
optional author annotation.


<a id="source-package-layout-and-v1-compatibility"></a>

### Package layout and V1 compatibility

| Location | Responsibility |
|---|---|
| `isoexec.models.<family>` | Existing V1 implementations and metadata; old imports remain valid |
| `isoexec.models.v1.<family>` | Explicit V1 construction exports referencing those same classes and importers |
| `isoexec.models.v2.<model>` | Directory for built-in three-file V2 packages |
| `isoexec.model.v2` | Shared V2 source/preparation machinery, without model-family rules |

Phase 1 separates the versioned entry points without relocating the old V1
implementations. The V1 packages expose `Model` and `model_config_from_hf`.
Their implementation submodules, such as `config.py` and `weights.py`, retain
their original import paths. No import hooks or duplicate module loading are used.

`isoexec.models.v1.component_model_for(checkpoint_dir)` constructs through the
versioned V1 namespace. Existing `isoexec.models.component_model_for()` calls
retain their checkpoint routing and original class identities. V1 metadata
functions in the versioned namespace reuse the existing owners as well.

The V2 namespace exports `ModelSource` for convenience; it is the same class as
`isoexec.model.v2.ModelSource`. No built-in V2 model is claimed in Phase 1.
The Qwen3.5-0.8B package belongs to Phase 7 of the implementation plan.


<a id="source-three-author-files"></a>

### Three author files

An author package contains three files:

| File | Construction contract |
|---|---|
| `config.py` | `build_config(raw_config)` returns the model's own configuration |
| `model.py` | `Model(config)` returns the authored `torch.nn.Module` |
| `weight.py` | `weight_map(model) -> WeightMap` maps canonical tensors to checkpoint keys and optional transforms |

The package may be an ordinary or [namespace Python package](https://docs.python.org/3.12/reference/import.html#namespace-packages),
so an author does not need a fourth `__init__.py` export file. It must be importable
on every worker. It is selected explicitly, without inspecting checkpoint family
names or changing the V1 folder resolver.

For example, this is a minimal **meta-only** package for this phase:

```python
# my_models/demo/config.py
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    hidden: int
    vocab: int


def build_config(raw_config):
    return Config(hidden=int(raw_config["hidden"]), vocab=int(raw_config["vocab"]))
```

```python
# my_models/demo/model.py
from torch import nn
from isoexec.nn import Embedding, LMHead


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = Embedding(vocab=config.vocab, hidden=config.hidden)
        self.head = LMHead(vocab=config.vocab, hidden=config.hidden, tied_to=self.embed.weight)

    def forward(self, input_ids, seq):
        return self.head(self.embed(input_ids) * 0.5)
```

```python
# my_models/demo/weight.py
from isoexec.models.v2 import WeightMap


def weight_map(model):
    return WeightMap({"embed.weight": "model.embed_tokens.weight"})
```

`weight_module()` only resolves the module when explicitly requested; it does
not load tensors. Phase 4 `prepare_model()` validates its mapping against the
whole inventory; `materialize_stage()` loads local slices. The minimal example
above illustrates the three files; a PP model also needs logical decoder layers.


<a id="source-construction-and-execution-boundaries"></a>

### Construction and execution boundaries

```python
from isoexec.models.v2 import ModelSource

source = ModelSource("my_models.demo")
raw_config = {"hidden": 32, "vocab": 64}
model = source.build_meta(raw_config)
```

The shared construction entry point also accepts this descriptor:

```python
from isoexec.models import build_component_model

model = build_component_model(source, raw_config)
```

Passing a package **string** to `build_component_model()` retains the V1 contract
(`Model` and `model_config_from_hf` exports). Passing `ModelSource(...)` selects V2.
The router does not guess the API version from package names or file contents.

`isoexec.build(source, raw_config=..., checkpoint=..., ...)` now constructs eager
or Megatron trainer programs. `isoexec.register("vllm", model=source,
raw_config=..., checkpoint=..., ...)` returns native engine kwargs carrying the
JSON source/configuration descriptor. These routes are selected before V1 config
loading, without guessing the version from checkpoint names. Other V2 hosts
require their own adapter and fail explicitly. V1 routes remain unchanged.

The public lifecycle split is unchanged: trainer/eager execution uses
`build()`, while engine installation uses `register()`. Meta construction is
not executable model admission; the example's component operations are unbound.


<a id="source-worker-reconstruction-and-identity"></a>

### Worker reconstruction and identity

The source crosses worker boundaries as a plain dictionary with exactly
`api_version` and `package`, encoded using JSON when a byte/text transport is
needed. Use `to_dict()` and `from_dict()` instead of serializing the Python object.
The raw model config travels separately as JSON-compatible data; parsing receives
a private copy. The constructor runs with
PyTorch's default device set to `meta`; registered parameters and buffers must
remain on meta. Import errors inside author code retain their original cause.

```python
import json
from isoexec.models.v2 import ModelSource

# Sender: only data crosses the worker boundary.
source = ModelSource("my_models.demo")
message = json.dumps({
    "source": source.to_dict(),
    "raw_config": {"hidden": 32, "vocab": 64},
})

# Worker: validate the descriptor, then reconstruct from the installed package.
data = json.loads(message)
source = ModelSource.from_dict(data["source"])
model = source.build_meta(data["raw_config"])
```

`from_dict()` requires integer API version `2`, rejects missing/unknown fields,
and validates the package name without importing it. Phase 1 code and its fresh
worker test do not use `pickle`/`cloudpickle` for source transport. A framework's
own RPC implementation remains outside this descriptor contract.

| Input | Meaning |
|---|---|
| `source.package` | Importable Python package identifying the authored definition |
| `source.api_version` | Fixed value `2`, identifying the source contract |
| `raw_config` | Separate model configuration parsed by that package's `build_config()` |

Workers reconstruct the definition locally. The descriptor does not carry a live
`nn.Module`, CUDA tensors, checkpoint bytes, framework configuration, or a closure.
The caller is responsible for making the same package/configuration available in
each worker environment. Package names alone do not attest equal installed code;
[Phase 6](#phase-6-ownership-and-synchronization) specifies source/configuration/dataflow
digests and checkpoint identity.


<a id="source-actionable-errors"></a>

### Actionable errors

| Failure | Required action |
|---|---|
| Invalid package name or `__main__` | Use a dotted package that can be imported in a fresh worker |
| Invalid source fields or API version | Send exactly `package` and integer `api_version=2` via `to_dict()` |
| Missing package or role module | Make `config.py`, `model.py`, and `weight.py` available on the worker's Python path |
| Missing `build_config()` or `Model()` | Add the named callable to the module named by the error |
| Constructor returns a non-module | Return the authored `torch.nn.Module` |
| A registered tensor is not on `meta` | Remove explicit device allocation from construction; the error names the parameter/buffer |
| Missing dependency inside author code | Install or fix that dependency; the original `ModuleNotFoundError` is preserved |
| V2 source passed to the V1-only constructor | Use the shared constructor or `source.build_meta()` |
| Missing V2 `raw_config` or checkpoint | Supply raw model data and an HF/local safetensors checkpoint |
| Unsupported V2 host, root or native boundary | Follow the named adapter/input/layout diagnostic |

Package modules and configuration parsing must not initialize CUDA or install a
framework runtime. Constructor validation can reject materialized registered
tensors; it is not a sandbox for arbitrary Python side effects in author code.

Source construction is not model admission. Phase 2 capture collects
Inventory/ModelContract and validates dataflow and layer mapping separately;
Phases 3/4 provide stage extraction and storage preparation; Phase 5 provides
the [native execution/input contract](#phase-5-native-runtime-adapters). Distributed source/precision
fingerprints and weight-version acknowledgement are described in Phase 6;
completed GPU evidence and its limits are recorded in Phase 8.
The returned object is the author's module, not a replacement model or native plan.


<a id="phase-2-export-capture"></a>

## Phase 2: export capture and abstract contracts


Component output metadata is now inferred by `Component.abstract_output()` through
its existing forward and operation-owned abstract bindings. V2 MoE returns the
original hidden-state input dtype; LMHead retains FP32 logits. This corrects the
former component-type output-spec table. Stage extraction is described in
[partitioning](#phase-3-stage-partitioning).

Phase 2 uses `torch.export.export(..., strict=False)` followed by
`ExportedProgram.run_decompositions(decomp_table={})`. **The reason for replacing
symbolic FX is support for activation `+=`: later alias/view reads must observe
the mutation.** PyTorch owns functionalization; IsoExec does not rewrite `+=`
manually or introduce model-family exceptions. FX `GraphModule` remains the
executable representation, with no symbolic-trace fallback.

This is local capture and mapping, not stage extraction or native PP admission.
The original eight-phase plan is unchanged. Phase 3 now splits the normalized
program locally; later phases connect native runtimes and qualify PP2/PP4.

Construction and capture pin dtype-less floating factories to `torch.float32`.
Explicit component, parameter and activation dtypes still come from the authored
configuration and precision contract; this does not convert BF16 model weights
to FP32. The caller's previous default is restored on success and failure.
Preinstance capture keys use this same canonical default, so a native worker's
ambient BF16 default does not create a different model definition or constant.

An ATen forward graph cannot preserve arbitrary backward-only author effects.
Capture explicitly rejects custom `autograd.Function`, tensor backward hooks,
and authored grad/inference/autocast mode regions, including `@torch.no_grad()`
helpers. Those effects need a separate supported contract; they must not silently
train with the forward decomposition's backward. Explicit `detach()` remains a
captured tensor operation. Existing opaque Components retain their actual
runtime implementations and backward behavior. Calling capture itself under
`torch.no_grad()` remains supported; that enclosing preparation context is
distinct from a region changed by the authored forward.

Authored ATen operations tagged `torch.Tag.nondeterministic_seeded` are refused
in the raw exported graph, **before** `run_decompositions()` or dead-code
elimination. This includes used and discarded random draws, Bernoulli sampling
and active dropout. Discarding a draw still changes later RNG values; preserving
tensor dependencies alone does not preserve that observable effect. The error
is `PP_CAPTURE_UNSUPPORTED` and names the operation, source location and action.
V2 needs an explicit RNG-effect contract for native scheduling, microbatches and
recomputation before admitting such authored operations. A `pipeline_layers()`
annotation cannot repair this. Randomness inside an admitted opaque Component
remains owned by that Component's runtime contract.


<a id="capture-capture-api"></a>

### Capture API

```python
from isoexec.models.v2 import ModelSource
from isoexec.model.v2.capture import capture

model = ModelSource("my_models.decoder").build_meta(raw_config)
captured = capture(model, (example_input_ids,), seq=example_seq)
print(captured.program.code)
print([(layer.index, layer.path) for layer in captured.layers])
```

The internal preparation API requires example inputs. The integration owns
these examples and their shape policy; authors still write only `config.py`,
`model.py`, and `weight.py`. Optional `Model.pipeline_layers()` remains a method
on the model, not a fourth file. For an authored `forward(input_ids)`, the
separate `seq=` input belongs to the generated program. Capture supplies it to
registered components that declare a sequence-context dependency, while invoking
the authored Model and Blocks with only their own arguments. Generated graph
inputs, input guards, layouts and runtime component calls still include `seq`.
The context comes from the current trace input and is released after that trace;
there is no runtime ambient context or retained example tensor.

Existing authored forwards that explicitly accept `seq` keep their calling
convention:

```python
captured = capture(model, (example_ids,), {"seq": example_seq})
```

Those forwards keep responsibility for passing `seq` to their components;
automatic injection applies only when capture supplies an internal sequence
input. Supplying both an authored `seq` and an internal `seq=` is rejected.

`CaptureInputs.seq` carries the internal context from `text_inputs()` through
train/eval capture and vLLM pre-instance capture. `dynamic_shapes` describes the
complete canonical input tuple, with the internal `seq` last. A built eager
model uses the complete program signature. An authored `forward(input_ids)`
produces `built(input_ids, seq)`; additional defaulted, keyword-only or variadic
author parameters make the extra context keyword-only (`built(..., seq=seq)`).

The standard text provider's `max_tokens` is an explicit capture bound, not a
runtime truncation limit. Inputs beyond the captured shape/value constraints
fail before component execution with their actual shapes, recorded ranges and
an instruction to rebuild with a sufficient bound. Framework adapters must
resolve that bound from their real packed-input limits instead of silently
reusing the provider's default for a larger production workload.

`CaptureInputs.root_layouts` is native-provider metadata, not another author file.
Each `RootTensorLayout` names a root pytree tensor leaf and declares global
metadata or CP-local tokens with their axis. The trainer text provider declares
IDs and positions local, with positions on their actual last dimension; packed
offsets remain global. The engine profile retains its own input ownership.
Declarations follow exact Tensor identity aliases already enforced by export's
input guard, so `input_ids` and its `seq.input_ids` alias cannot disagree.
Conflicting aliases or invalid paths/axes refuse capture. The program retains
only paths/layouts, not real capture tensors. Generic CP execution with missing
tensor-leaf declarations reports the missing paths and asks its native provider
to populate `CaptureInputs.root_layouts`.

Plain configuration state may include `SimpleNamespace`, `functools.partial`,
`range`, and `collections.defaultdict`; capture copies their fields, arguments,
factory and ordered entries while preserving internal aliases. This allowance
does not authorize arbitrary objects, generators, callback effects, or mutation
of persistent author state during forward.

The accepted standard text-only entrypoint uses `torch.int64` root token IDs.
Its production adapter must build capture examples and normalize real integer
token IDs using that same specification, rejecting floating-point token IDs.
This is scoped to the text-model adapter; generic capture does not coerce inputs,
and hidden states/other fields keep their own dtypes. Current tests use int64;
the production input provider is still pending runtime integration.


<a id="capture-default-text-input-dtype"></a>

#### Default text input dtype

The standard text-model root parameter `input_ids` accepts int32 or int64 by
default, with no model declaration or policy import. Internal entry normalization
converts int32 to canonical int64 before both export and execution; int64 tensors
are reused. The authored forward consistently sees int64, so dtype-dependent
branches cannot silently disagree with the captured program. Exact dtype guards
remain in place.

Other parameters and intermediate activations are not converted. A generic model
without an `input_ids` parameter keeps its existing exact-dtype input contract.
The helper follows the declared text-entry convention, not a model-family name,
first-argument heuristic or weight dtype. Floating-point/bool/None `input_ids`
are rejected.

Repeated references to the same token Tensor are converted together; caller
inputs and unaffected containers remain unchanged. Int32 inputs with distinct
storage-alias peers fail instead of silently breaking alias relationships.
Whole captured and partitioned programs normalize at their root entry. Direct
StageModule calls take canonical inputs; native adapters must use the same
internal normalization before binding them. Phase 5 now implements the shared
[text-input provider and native root binding](#phase-5-native-runtime-adapters); generic capture still
uses the explicitly supplied example contract.

Shapes are static by default. `dynamic_shapes`, when supplied, is a tuple in
`forward` parameter order, including default and variadic parameters. Entries
follow PyTorch's nested dynamic-shape format. For example, a two-Tensor forward
can share a symbolic leading dimension:

```python
tokens = torch.export.Dim("tokens", min=2, max=128)
captured = capture(model, (hidden, residual),
                   dynamic_shapes=({0: tokens}, {0: tokens}))
```

Export's shape/range/static-value guards remain in the executable program.
Tensor metadata and duplicate-input identity assumptions are checked as well;
an input that violates capture assumptions fails before component execution.
Dynamic tensor inputs currently require canonical contiguous layout. Different
shape policies, dtypes, devices, grad flags, or input alias patterns require a
matching capture, rather than silent reuse. A root `SequenceContext` is a keyed
pytree; its host integers are specialized unless declared dynamic, and its
optional-field structure is specialized. The standard `text_inputs()` provider
declares `max_q` and `max_kv` dynamic. Generic captures that leave these integers
static require a matching capture when their values change, even with dynamic
token shapes.

The model must be unplaced. Meta construction is normal; CPU models are useful
for numerical checks. Capture prepares component-owned output policies, but does
not load weights, place the original model, bind its runtime OpTable, or initialize
a native runtime. Metadata inference uses an isolated copy at logical degree-one
geometry, with a private AbstractOpTable; this is not a deployment topology limit. Public V2 `build()`/`register()` remain guarded
until the later adapters are connected.


<a id="capture-component-boundary-and-execution"></a>

### Component boundary and execution

```text
capture: prepare_output_contract() on original components
    -> Component.abstract_output(): isolated component copy + FakeTensors
    -> existing component.forward() + AbstractOpTable
    -> output shape / dtype / stride / device
    -> opaque export marker + PyTorch functionalization
    -> original component calls + executable output metadata checks
```

`Component.abstract_output()` runs the same component forward on a private copy
with unsharded degree-one geometry. Only that copy receives abstract operation
bindings; the author model remains unplaced and keeps its original parameters,
ties and slots. Pure PyTorch operations reuse their current definitions. Opaque,
value-dependent operation cores have explicit OP-level metadata rules. Unknown
operations fail with a request for their abstract contract. There is no component
or model-family dtype switch in the exporter.

Abstract execution excludes its inner operations from the surrounding export
trace. The trace retains component markers, which have no real numerical kernel.
Normalization replaces every marker with the original component call and OpTable
dispatch. Shape/stride expressions remain live, including padded LMHead outputs
whose trimmed vocabulary has noncontiguous strides. Output checks compare dtype,
shape, device, stride and storage offset and reject input aliases/lazy views.
These checks are not a proof of numerical or distributed equivalence.


<a id="capture-moe-output-policy-and-compatibility"></a>

#### MoE output policy and compatibility

Before capture, the generic preparation walk calls each component's
`prepare_output_contract()`. MoE selects `boundary_out_dtype="input"`; its real
forward records the ORIGINAL hidden-state dtype and casts only the complete
routed/shared result at the final component boundary. The same cast covers the
normal and `combined_local` returns. Router/accumulation precision is unchanged.
Abstract execution observes this real cast, so BF16 inputs produce BF16 metadata
and FP32 inputs produce FP32 metadata where the underlying operations admit them.
The source includes a TODO for the user's discussion with Alex about the final
precision contract and native fused paths.

Unprepared V1 MoE keeps its existing binding result and facts. V2 preparation is
idempotent and precedes placement. It does not globally alter the shared combine
operation or replace an existing native model. A backend that already rounded to
BF16 cannot recover a wider-precision result by upcasting: native precision and
placement admission must still prove compatibility. This CPU phase does not
qualify new GPU dtypes, native fused MoE kernels or distributed gradients.

For direct component inspection, use:

```python
component.prepare_output_contract()
fake_output = component.abstract_output(example_hidden, example_seq)
print(fake_output.shape, fake_output.dtype, fake_output.stride())
```

Normal model authors do not need these internal calls: `capture()` prepares them.
There is no extra author file or new required model annotation.

The component metadata envelope accepts a Tensor or a pytree of Tensors. Every
output must have strided storage with zero storage offset,
no lazy conjugate/negative flag, no alias to input/parameter/buffer storage, and
no observable argument mutation during abstract execution. Capture outside
`torch.inference_mode()` with ordinary example tensors; `torch.no_grad()` is
supported. This preparation restriction does not prohibit later native inference
execution. Input value-dependent validation remains a runtime/adapter obligation.

The original runtime `SequenceContext` still reaches restored components, so
existing cache identity is preserved. OP-owned RoPE metadata does not execute
runtime angle-cache writes; outer authored reads/writes of those caches remain
refused. MoE's legacy `aux` dictionary writes remain outside this pure capture
contract. Use `return_aux=True` to return `(hidden, scores_full)` explicitly;
both tensors follow the caller's token stream, including under SP. The authored
model can return `(logits, {name: scores})` while retaining its terminal LMHead.
The abstract table describes logical unsharded operation semantics, not the exact
intermediates of every fused runtime implementation.


<a id="capture-component-registration"></a>

### Component extension contracts

Ordinary enclosing `nn.Module` blocks expose their child calls to capture.
A derived `isoexec.nn.Component` is an opaque execution boundary and requires
exact-class registration through `register_capture_component()` at import time
in `model.py`. See the
[authoring example](../../../docs/nn-component-api.md#pipeline-explicit-component-extensions).

Registration does not infer or replace `abstract_output()`, tensor axes/state,
token layout, numerical facts, or OpTable placement. These remain the
Component's contract; inherited methods are valid only when their semantics
still apply. The example retains MLP layout and invokes its resolved operations.
Capture restores this actual derived instance, rather than substituting a
builtin MLP. Register at import time so every worker sees the same definition.

Subclasses require their own registration. Changing a registered class's
`forward()` afterward, hooks, and instance `forward` replacements remain
unsupported. A newly registered opaque component cannot hide other stateful
invocations: compose Attention/GDN and other stateful components in an ordinary
`nn.Module` so capture can validate their individual calls. Unknown types fail
with an authored location and a request for `register_capture_component()`.
No fourth author file or runtime-specific annotation is required.

The registered definition is restored as the actual runtime component.
Registration supplies identity and admission, not an inferred implementation of
the component's numerical or state semantics. Source:
[exact-class registration](component_capture.py).


<a id="capture-artifact-and-mapping"></a>

### Artifact and mapping

| Field | Meaning |
|---|---|
| `program` | Normalized executable `GraphModule`, original components, input guards |
| `calls` | Module invocations, original FQNs/types, parent calls and scoped nodes |
| `layers`, `layer_source` | Ordered logical layers, inferred or explicitly annotated |
| `head` | Original terminal LMHead call, including its actual keyword arguments |
| `inventory` | Existing logical tensors, shard axes and tied aliases |
| `contract`, `state_nodes` | Existing ModelContract and captured stateful call owners |
| `training_modes`, `execution_modes` | Model/ambient settings used for capture |

Automatic inference requires one unambiguous serial `ModuleList` whose members
have unique registered paths, execute once in order, contribute to the head and
cover the computational component calls. Names such as `layers` and `blocks`
have no special meaning. Nested candidate lists or independent branches require
an explicit mapping:

```python
def pipeline_layers(self):
    return self.units
```

The method returns existing modules in logical-layer order. An invalid explicit
mapping never falls back to inference. Strings, overlapping scopes, aliases,
unregistered modules, unused layers, repeated enclosing-layer invocations and
tuple groups are refused. One enclosing module represents one logical layer.
An explicit mapping can describe a fixed DAG; it does not admit the later PP
boundary payload or layout. Inter-layer tensor work remains in the graph.

Each stateful module executes once per root forward. An opaque built-in composite
owns its children's state sites. Weight tying remains allowed. The author returns
one terminal `isoexec.nn.LMHead` output directly, with no post-head operation.

Artifacts remain local to a worker. Send Phase 1 JSON source/configuration fields
and capture locally; do not pickle GraphModules, model objects or callables.


<a id="capture-mutation-and-refusal-boundaries"></a>

### Mutation and refusal boundaries

Supported activation `+=` and named-view mutation are functionalized and checked
against eager forward, input gradients and parameter gradients. This does not
promise all in-place syntax is valid:

- Writes to user-input tensors or persistent parameters/buffers require writeback
  semantics and are refused by exported output-signature validation.
- Some slice assignments produce `aten.copy.default`, whose backward is missing
  in the tested PyTorch 2.11 environment. These are explicitly refused; a valid
  functional expression is required. No homemade decomposition is installed.
- Tensor-dependent Python control flow, unsupported higher-order regions and
  changing grad/inference/autocast context around component calls are refused.
- Hooks, instance `forward` overrides, custom Component implementations without
  export contracts, or executable authored children hidden inside an opaque
  component are refused. Put composition in an ordinary `nn.Module`.
- Configuration branches are fixed at capture. Keep Python configuration/external
  state immutable; do not use runtime object identity/type inspection as dynamic
  dispatch. Capture is not a sandbox for arbitrary Python side effects.

Registration/tensor/mode/scalar/dtype snapshots detect common model mutation during
capture and annotation. Recapture after changing configuration or execution
settings. Phase 3 must retain the entry guards and functional value versions when
extracting stages; capture alone does not prove cross-rank alias or PP semantics.


<a id="capture-diagnostics-and-validation-scope"></a>

### Diagnostics and validation scope

`PipelineError` exposes `code`, `phase`, `model`, `location`, `reason`,
`required_information`, `action`, and `context`; `to_dict()` provides plain error
data. Original causes and authored source locations are retained where available.

| Code | Action |
|---|---|
| `PP_CAPTURE_UNSUPPORTED` | Fix the named unsupported operation, effect or export input contract; layer annotation cannot fix it |
| `PP_LAYERS_REQUIRED` | Add `pipeline_layers()` returning ordered existing modules |
| `PP_LAYERS_INVALID` | Correct the named reference/order/scope conflict |
| `PP_STATEFUL_INVOCATION` | Invoke each stateful module exactly once and remove ambiguous module aliases |

Later phases add assignment/boundary/native admission and worker error propagation.
Runtime input-contract violations fail directly before unplaced kernels execute.

Validation uses a small non-Qwen CPU fixture, exact forward/gradient comparisons,
original component/OpTable identity, tied weights and negative controls. Meta
Attention/GDN capture checks state references, not native kernels or PP transport.
All PR Python files must pass the scoped repository `basedpyright` standard gate.
Historical symbolic-FX receipts remain separate from current export evidence.

Primary sources: [PyTorch export](https://docs.pytorch.org/docs/2.11/export.html),
[custom operator fake implementations](https://docs.pytorch.org/docs/2.11/library.html#torch.library.register_fake),
[capture implementation](capture.py), [component boundary](export_boundary.py),
[component abstract execution](../../nn/abstract.py),
[operation metadata bindings](../../ops/abstract.py),
[input guards](export_inputs.py), [normalization](export_normalize.py),
[layer mapping](layers.py), [existing model contracts](../sema.py).


<a id="phase-3-stage-partitioning"></a>

## Phase 3: stage partitioning


Phase 3 converts a captured logical program and native layer assignments into
local executable stages. It preserves authored operations and gradients; it
does not implement native scheduling, P2P communication, sharding or checkpoint
loading. Those remain later phases of the implementation plan.


<a id="partition-api-and-assignment-ownership"></a>

### API and assignment ownership

```python
from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition

captured = capture(model, example_args, example_kwargs)
# Example for four logical layers; production adapters supply native assignments.
stages = partition(captured, [(0, 2), (2, 4)])
stage = stages[pp_rank]
```

Assignments are ordered half-open `(start, stop)` ranges, one per stage. They
must cover every logical layer exactly once, without gaps or overlaps. Megatron
currently provides `(offset, count)` via its layer-assignment helpers; its adapter
will pass `(offset, offset + count)`. vLLM provides `(start, stop)` through
`get_pp_indices()`. The partitioner never invents a balanced allocation.
`partition()` returns one `StageModule` per assignment; it does not assemble a
callable whole model. CPU equivalence tests use the test-only
[`compose_stages()`](tests/partition_helpers.py) helper. That helper is not a
native scheduler or production communication path.

Prefix work belongs to the first stage, suffix/final norm/head work to the last.
Work between logical layers remains with the preceding layer in original graph
order. All dependencies are checked for forward stage order. Empty ranges are
represented by transparent stages carrying live values; this is a local graph
capability, not admission of an empty stage by a native backend. In particular,
the existing vLLM V1 wrapper rejects empty assignments.

Partition before placement/local parameter sharding. Stage modules retain the
original held components and tensors at original relative FQNs. They are not
replacement native model definitions and do not retain the full source model as
a hidden registered child.


<a id="partition-stage-input-and-output-contract"></a>

### Stage input and output contract

`stage.plan.inputs` gives the positional argument order for the generated stage.
Each `BoundaryValue` records its name, source and available metadata:

| Field | Meaning |
|---|---|
| `source="root"` | Original model argument that the runtime adapter must bind locally |
| `source="activation"` | Computed value carried from the preceding pipeline boundary |
| `kind` | Tensor, scalar, context, or explicitly unknown metadata |
| `shape`, `dtype`, `device` | Logical captured tensor metadata; symbolic dimensions are described as expressions |

Non-final stages return a tuple matching `stage.plan.outputs`; the final full
stage returns the original logits Tensor. Carry every value live across a cut,
including saved residuals and values consumed only several stages later. Empty
middle stages forward those values. No detach, value recomputation or implicit
cross-rank storage sharing is introduced.

For a model returning named auxiliary tensors, `stage.plan.aux_outputs` records
the names and graph nodes owned by that stage. The stage graph returns its normal
result together with that local dictionary. Auxiliary tensors are not inserted
into the hidden-state PP wire. `RuntimeStage.run()` keeps its normal result and
exposes `last_aux`; `return_aux=True` returns the result and dictionary without
retaining it. The eager and Megatron hosts expose `last_aux`. Megatron includes
auxiliary tensors in reentrant checkpoint outputs before rebuilding the dictionary,
so recomputation preserves the loss gradient instead of retaining no-grad values.
Loss composition and any cross-stage aggregation remain owned by the trainer.

Standard MoE load balancing is selected by the training configuration, not by a
Qwen-specific loss file. SkyRL users enable it with
`trainer.policy.megatron_config.moe_router_load_balancing_type=aux_loss` and
`trainer.policy.megatron_config.moe_aux_loss_coeff=0.001` (or another explicit
coefficient). `none` or a zero coefficient disables the native objective;
`router_aux_loss_coef` in the HF checkpoint does not enable it automatically.
The IsoExec SkyRL adapter prepares each layer's masked selection counts and full
softmax probabilities, then calls native `switch_load_balancing_loss_func` directly.
It sums the layer losses without pooling router statistics or averaging layers.

For a different objective, an author package can still export `build_aux_loss`
from `model.py`. This is an optional custom helper, not a requirement for Qwen.

`ModelSource.build_aux_loss(raw_config, metadata=..., placement=...,
aux_outputs=...)` resolves that optional builder. It receives a private copy of
the raw configuration, global `ModelMetadata`, local `Placement`, and the names
of that stage's declared auxiliary outputs. The builder validates its required
tensors and supported placement before returning an `AuxiliaryLoss` callable.
An absent builder or a `None` result selects no authored auxiliary loss. Native
load balancing can still be selected by the training settings above. Selecting
both an authored helper and native `aux_loss` is rejected to prevent duplicate
gradients. There is no model-name registry or automatic choice based on
`router_aux_loss_coef`.

The callable receives `(aux, token_mask, cu_seqlens)`: the current differentiable
outputs, a flat packed token mask, and padded sequence boundaries in those same
rows. It returns a weighted scalar loss and scalar metrics. A helper owns its
formula, coefficients, and token/layer/sequence reductions. It must produce a
finite differentiable zero for an entirely masked microbatch. New helpers may
require raw logits or other explicitly authored outputs; the adapter does not
interpret or rename `aux` keys. Adding a helper does not change the model's
forward graph or the trainer's backward/optimizer loop.

The IsoExec SkyRL adapter subclasses the existing wrapper only at
`forward_backward_mini_batch`, keeping SkyRL's PPO/SFT loss implementation
unchanged. Before Ray creates policy actors, configuration resolution selects an
IsoExec worker subclass whose registered `forward_backward` method scopes row
observations around the native worker body. Ray invokes the registered class
method, so installing an instance wrapper after actor creation is insufficient.
Auxiliary training refuses to run without that observation scope.
Within one schedule it pairs each forward with that microbatch's
original mask and padding metadata, using the microbatch counts supplied by SkyRL.
The host consumes the current differentiable `last_aux` after checkpoint outputs
have been restored. Native `MoEAuxLossAutoScaler` attaches the weighted auxiliary
loss to the output while preserving its forward values. The native schedule
scales auxiliary gradients; the adapter corrects for fully padded microbatches
so the objective averages over real microbatches. Recompute does not inject a
second loss. Context and tensor references are cleared on success or failure.

The adapter detaches only logging metrics and appends them to the existing
per-microbatch reports. SkyRL's reported task loss remains its original scalar;
auxiliary loss is reported separately. Forward-only scoring does not inject aux
gradients. No `_aux_loss_fn` field or added loss term is needed in SkyRL's source.

This is a per-layer, per-microbatch objective. With SP, the adapter reduces expert
assignment counts and valid-token counts over the TP group while preserving each
rank's differentiable probability slice. Each PP stage computes its own layers'
losses; the adapter merges stage metrics after the native schedule. DP follows
SkyRL's real-microbatch averaging. Auxiliary loss requires CP=1 and a MoE carrier
with `calculate_per_token_loss=False`. Standard `aux_loss` requires full softmax
probabilities; other native balancing modes and CP need their own statistics and
mask integration. These rules do not establish GPU correctness for untested
parallelism degrees or combinations.
Independently scheduled router-bias updates and their synchronization are outside
this loss interface.

Root arguments are distinct from activation payloads. For example,
`SequenceContext` is supplied by the adapter, not serialized as a KV-cache payload.
A later stage may also require a root Tensor; the adapter must satisfy that
requirement explicitly. Scalars or unknown boundary values must receive native
admission rather than being silently discarded or relabeled as hidden states.

The generated stages use canonical positional values and do not retain a
whole-model root calling convention. The test-only composition helper copies
the captured whole-model pre-hooks so positional/keyword parity and input-guard
refusals remain covered. Production adapters normalize root arguments before
binding stage inputs. Input guards execute once at the first stage; output
metadata checks stay with their corresponding component calls. Native worker
error propagation and remote input validation remain adapter work.

Captured metadata is logical and unsharded. Native TP/SP layouts and selected-row
head execution still require their later placement/adapter contracts. Changing
root dtype, optional-field structure or specialized Python values is not made
valid merely by splitting the graph. The standard text-root int64 decision and
pending production example-input provider remain unchanged.


<a id="partition-terminal-bodyhead-interface"></a>

### Terminal body/head interface

The final stage also exposes:

```python
final_stage = stages[-1]
head_args = final_stage.forward_body(*last_stage_args)
logits = final_stage.compute_logits(*head_args)
```

`head_inputs` names those cut values in order. The tuple can contain more than
one Tensor or scalar; it is not implicitly a single `hidden_states` argument.
The original LMHead call, arguments, keywords and trailing output validation are
preserved. The body contains no head execution, and `compute_logits()` does not
rerun the body. Held `get_attr` tensors stay with their consumer instead of
entering the activation tuple.

`body_program` and `head_program` expose the corresponding GraphModules for
inspection. They are views over the full stage's held objects, not independently
registered parameter owners. Stage methods refresh their held bindings so that
buffer replacement or `load_state_dict(assign=True)` does not leave stale
references. Use the StageModule methods rather than caching a graph view across
storage replacement. The existing stage still owns optimizer/checkpoint storage.

This interface is preparation for vLLM's separate logits call. It does not yet
implement vLLM row selection, local vocabulary geometry or native state binding.


<a id="partition-ownership-metadata"></a>

### Ownership metadata

The captured `ExecutionGraph`, and later `ModelMetadata`, retain the global
`Inventory` and `ModelContract`. Each StagePlan records its logical layers,
local module paths, input/output schemas, tensor bindings and projected state
contract.

- `TensorBinding.local_name -> canonical_name` preserves global identity. A final
  `head.weight` can map to a first-stage `lexicon.weight` even when the canonical
  name is absent from the final stage's module tree.
- Partitioning derives consumer stages from actual stage bindings. Each
  `PlacementEmissionPlan.consumer_stages` retains that result; global tensors
  without executable consumers remain in the global `Inventory` without a
  fabricated emission record.
- `canonical_tensor_ownership()` derives the authored logical owner from the
  global `Inventory`, independently of PP. `emission_plans` then assign
  consumers, per-stage aliases and a physical emitter. A unique held declared
  tie owner takes precedence; otherwise `first_consumer` chooses the emitter
  only for implicit sharing. A named explicit TieDecl owner must be held by
  exactly one consumer stage; missing or ambiguous owners raise an actionable
  error rather than changing policy. Every stage retains the same emission
  plans, including nonconsumer ranks needed by the native synchronization
  schedule.
- Partitioning derives state ownership from each captured stateful invocation
  node and projects the matching declarations/references into each
  `StagePlan.contract`. Opaque DecoderBlock children retain their original state
  IDs and paths. Persistent state shared across stage owners is refused; no
  cache transport is inferred from an activation dependency.
- Synced buffers retain their global declarations. Other held buffers/constants
  remain local attributes, with synchronization policy left explicit.

All StagePlans and GraphModules remain worker-local. Continue sending the Phase 1
JSON source/configuration data and reconstructing locally; no pickle transport
is added.


<a id="partition-errors-and-evidence"></a>

### Errors and evidence

`PP_ASSIGNMENT_INVALID` identifies malformed/gapped/overlapping/out-of-range
assignments. `PP_BOUNDARY_UNSUPPORTED` identifies a backward stage dependency,
missing global tensor/state identity, cross-stage persistent-state sharing,
placement before extraction, or a collision with StageModule adapter attributes.
Normal author names such as `head` remain valid. The reserved API names include
`plan`, `head_inputs`, `body_program`, `head_program`, `forward_body`,
`compute_logits`, `_head_programs`, and `_refresh_view`.

One CPU fixture covers PP2/PP4, an empty middle stage, cross-cut residual/view
mutation, input/parameter gradients, tied padded head, root keyword binding,
input guards, state projection and synced-buffer replacement. Separate local
probes cover dynamic token counts and leading/trailing empty stages. These
checks establish local graph equivalence, not native PP or distributed gradients.

`StagePlan.cross_stage_parameters` projects the completed global parameter
consumer map to each holding stage as immutable canonical-name/stage pairs.
Buffers are excluded. It does not select a gradient or emission owner and does
not make partition reject a representable graph. Native adapters consume the
facts for their current ownership-capability admission.

Primary sources: [partition implementation](partition.py), [terminal head split](head.py),
[Megatron assignment](../../runtimes/megatron/host.py),
[vLLM assignment](../../runtimes/vllm/wrapper.py),
[PyTorch FX GraphModule](https://docs.pytorch.org/docs/2.11/fx.html#torch.fx.GraphModule).


<a id="partition-diagnostics-and-failure-handling"></a>

### Pipeline diagnostics and failure handling

The [component API](../../../docs/nn-component-api.md#pipeline-layer-mapping)
explains how authors use automatic inference and `pipeline_layers()`.
This section records internal partition and diagnostic requirements.

A **module reference** is an existing `nn.Module` object. Its **FQN** is its
fully qualified path in the current model tree, such as `decoder.blocks.0`.
IsoExec resolves references against the model tree and preserves them through
recorded invocations and normalized graph scopes. A rename changes the FQN for
the new build and may require checkpoint-mapping changes; references avoid a
second list of author-maintained string paths.

For example, if the native assignment distributes four layers across two ranks, IsoExec can derive these stages from the actual dataflow:

```text
Stage 0: input_ids → embed → Block 0 → Block 1 → boundary values
Stage 1: boundary values → Block 2 → Block 3 → × 0.5 → norm → head
```

Functional operations such as multiplication and residual additions must be preserved even though they are absent from the annotation. The graph determines which activation values cross a boundary, potentially including multiple tensors. Execution on a selected backend still requires adapter capability and layout validation.

The state contract and runtime bindings retain ownership of persistent KV/GDN caches. A graph boundary does not implicitly turn every cache into a PP payload. The complete authored `forward()` still ends with `LMHead` logits; the adapter handles the body/head separation required by vLLM.

<a id="pipeline-5-required-partition-failure-diagnostics"></a>

#### Diagnostic fields

A failure reaches the caller as an exception. Capture and mapping failures use `PipelineError` from `isoexec.model.v2.graph`, including plain diagnostic fields through `to_dict()`. Assignment and backend-boundary failures additionally require the context below. Logging a warning or returning an apparently usable model is insufficient.

Each error must include:

| Field | Information the user needs |
|---|---|
| `code`, `phase` | Failure category and whether it occurred during capture, layer mapping, partitioning, or backend admission |
| `model`, `location` | Model, annotation index, module path/FX node, and authored source location when available |
| `reason` | Observed evidence and why execution cannot proceed, such as two candidate layer hierarchies |
| `required_information` | Information the author must supply; explicitly use `none` when information is not missing |
| `action` | An actionable correction, with a minimal code example when useful |
| `context` | For partition failures: backend, requested PP, layer assignment, failing boundary, and known tensor layouts |


<a id="pipeline-example-1-ambiguous-layer-inference"></a>

##### Example 1: Ambiguous layer inference

```text
[PP_LAYERS_REQUIRED] Cannot uniquely infer PP logical layers.
phase: layer_mapping
model: MyModel
reason: Both outer blocks and their nested blocks are candidate layer units.
candidates:
  outer: [blocks.0, blocks.1]
  inner: [blocks.0.units.0, blocks.0.units.1, blocks.1.units.0, blocks.1.units.1]
required_information: Ordered existing nn.Module instances representing logical decoder layers.
action: Add Model.pipeline_layers() and select the intended layer level.
example: If each outer block is one logical layer, return self.blocks.
docs: docs/nn-component-api.md#pipeline-layer-mapping
```

This is the case that requires `pipeline_layers()`. Diagnostics may list candidate interpretations, but must not choose the author's intended model grouping by guesswork.


<a id="pipeline-example-2-invalid-annotation-format"></a>

##### Example 2: Invalid annotation format

```text
[PP_LAYERS_INVALID] pipeline_layers()[1] is not an nn.Module.
phase: layer_mapping
model: MyModel
location: Model.pipeline_layers()[1]
observed: str "blocks.1"
required_information: The existing module instance for logical layer 1.
action: Return self.blocks[1], not "blocks.1".
```


<a id="pipeline-example-3-complete-information-but-an-unsupported-backend-boundary"></a>

##### Example 3: Complete information, but an unsupported backend boundary

```text
[PP_BOUNDARY_UNSUPPORTED] The selected adapter cannot execute the required stage I/O.
phase: backend_admission
context: Report the actual backend, PP degree, source stage and destination stage here.
boundary: blocks.1 -> blocks.2
required_values: [hidden_states, saved_residual]
reason: Report the concrete missing transport/layout capability, with expected and actual specs.
required_information: none
action: Use a supported partition/backend configuration, or implement the missing adapter capability.
```

This is a diagnostic template, not a claim that vLLM cannot transport multiple tensors. The implementation must identify the capability actually missing from the selected adapter. Adding `pipeline_layers()` does not repair this failure; a framework capability gap must not be presented as missing author metadata.


<a id="pipeline-6-match-the-correction-to-the-failure"></a>

#### Required corrections

| Code | Cause | Required information or correction |
|---|---|---|
| `PP_CAPTURE_UNSUPPORTED` | Fixed dataflow cannot be captured, for example because of a tensor-dependent Python branch | Identify the source/operation and require supported fixed dataflow or an existing component; a layer annotation cannot repair capture |
| `PP_LAYERS_REQUIRED` | No unique layer mapping and no explicit annotation | Supply ordered existing module references through `Model.pipeline_layers()` |
| `PP_LAYERS_INVALID` | Invalid element type, newly constructed/unregistered module, ambiguous alias, overlapping scopes, incorrect order, or an unexecuted declared module | Identify the annotation index, paths, and observed invocation order; correct the mapping/registration instead of reordering the graph to fit an invalid annotation |
| `PP_STATEFUL_INVOCATION` | A stateful module is invoked repeatedly within one root-forward dataflow | Report its path and every invocation site; repeated annotation entries do not create independent state. Intentional state sharing or repeated invocation requires a separate semantic extension |
| `PP_ASSIGNMENT_INVALID` | Native assignment is incompatible with the layer count or requested PP | Report the layer count, PP configuration, and native constraint; correct deployment configuration instead of inventing extra layers |
| `PP_BOUNDARY_UNSUPPORTED` | The required values are known, but the adapter cannot implement their transport, layout, or state dependency | Report producers/consumers, values, shapes/dtypes/layouts, and missing capability. If component metadata is missing, identify the component and field; do not indiscriminately request author-written stage I/O |

The stateful-invocation rule concerns one authored root-forward dataflow. It is distinct from successive decode forwards or activation-checkpoint recomputation. Weight tying is also distinct from reusing state; diagnostics must preserve these distinctions.

Export constraints and unsupported Python control flow still need validation. Supplying a layer list does not repair capture, missing mutation semantics, or unsupported runtime state effects. In-place syntax alone is not a refusal: the selected frontend must functionalize supported activation mutations and preserve the affected reads. [Export requirements](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export.html)


<a id="pipeline-7-failure-handling-requirements"></a>

#### Worker failure handling

1. Report failures discoverable during capture, mapping, or partitioning before actual execution. Checks requiring native worker settings must report failures to the driver/user during worker initialization.
2. Propagate worker-initialization failures through the framework's error mechanism. Do not swallow exceptions and leave other ranks waiting for a stage that will never run.
3. Preserve the original cause and relevant authored location when wrapping an exception. A generic "build failed" message is insufficient.
4. Never silently switch to PP=1, ignore an explicit annotation, discard boundary values, or substitute a different native model.
5. Capture, validate, and partition again after a correction. Changes to modules, dataflow, or deployment configuration invalidate an unverified previous StagePlan.

Primary sources: [logical-layer validation](layers.py),
[error representation](graph.py), [partitioning](partition.py),
[model contracts](../sema.py), [state invariants](../../state/README.md#invariants).


<a id="phase-4-storage-and-placement"></a>

## Phase 4: placement and storage preparation


Phase 4 prepares a stage's local storage from the same global model facts used
for capture. It reuses existing tensor slicing, component placement, OP binding
and packing implementations. It does not replace native scheduling or implement
new distributed semantics. The Phase 5 Megatron/vLLM execution contract is
documented in [native runtime adapters](#phase-5-native-runtime-adapters).


<a id="preparation-author-checkpoint-contract"></a>

### Author checkpoint contract

The third author file defines `weight_map(model) -> WeightMap`. `model` is the
complete, unplaced authored module, before PP extraction or EP pruning.

```python
# my_models/demo/weight.py
from isoexec.models.v2 import WeightMap


def weight_map(model):
    return WeightMap({
        "lexicon.weight": "model.embed_tokens.weight",
        "blocks.0.ffn.gate": "model.layers.0.mlp.gate_proj.weight",
        # Continue for every canonical parameter and declared synced buffer.
    })
```

Keys are canonical `Inventory` names, including synchronized buffers. Tied
parameters have one owner entry even when a later PP stage holds only an alias
such as `head.weight`. The map must cover the complete inventory exactly; local
stage filtering happens inside IsoExec. A checkpoint's redundant tied head key
can be explicitly listed in `ignored_keys`; it is not guessed from its name.

Values may be checkpoint key strings, `WeightRef(key, transform)`, or a local
`WeightRecipe`. A legacy transform receives a private full checkpoint Tensor
copy on CPU and must return the full logical
Tensor. It may transpose, pack, or explicitly pad values. The loader validates
the resulting full shape, then applies the existing `LocalSpec.slice()` and
converts to the declared destination dtype. There is no implicit padding,
missing-key initialization, or model-family key handling. Transform callables
come from the installed author package; they are not serialized to workers.

All mapped source encodings are inspected from checkpoint metadata before any
destination write or transform callback. Ordinary floating casts remain within
the supported source/storage contract. Raw FP8 or integer codes are refused:
an arbitrary `WeightRef` transform followed by a dtype cast is not a qualified
dequantization policy. This PR does not add quantized checkpoint loading.

`WeightRecipe(sources, read_plan, build_local)` declares one or more checkpoint
dependencies, projects `LocalSpec` onto explicit source slices, and builds only
the local logical tensor from owned CPU pieces. The additive API, generic row
helpers and validation limits are described in
[V2 weights](#checkpoint-mappings-and-local-recipes).

`ignored_keys` and `ignored_prefixes` are explicit allowances for checkpoint
entries that are not part of this model. Missing mapped keys and other unknown
keys fail before copying. A transform/read/refresh failure can happen after
partial copying; the stage remains blocked until a complete successful reload.
The caller must stop in-flight execution before reloading. This storage API
does not implement the native sleep/barrier/update protocol planned for Phase 6.

Both a local `.safetensors` file/directory and an HF repository ID use the same
reader. HF resolution uses `snapshot_download` with an optional `revision` and
requires `huggingface_hub`; local files do not. No `from_pretrained()` model
construction, PyTorch pickle checkpoint, or full checkpoint download is required
for the local tests.


<a id="preparation-component-binding"></a>

### Component placement and operation binding

This component setup contract is shared by V1 and V2. The V2 preparation path
applies it to the extracted stage's original components.

A unified model constructs `Attention`, `GDN`, `LatentAttention`, `MoE`, `MLP`,
`RMSNorm`, `Embedding`, `LMHead` and `DecoderBlock` as ordinary modules. Constructors
register global tensor shapes on meta; forward calls the numerical bindings held
by the components.

A component declares tensor axes, engine state requirements and effective model
configuration. `inventory(model)` derives the tensor and state inventory from the
constructed tree. `place(model, placement)` applies placement once and creates a
private production `ops.table.OpTable`; an internal caller can supply an existing
per-build table with `op_table=`.

Placement calls `Component.apply_placement(placement, site=..., op_table=...)`.
The component derives local activation geometry, resolves operations through the
table, and constructs placement-dependent communication seams. Bindings live in
`OpSlots` as immutable `core.bindings.BoundOp` values. Forward uses their retained
callables directly, without table lookup in the token execution path.

Engine-managed attention and recurrent-state operations remain unresolved until
the adapter calls `attach_core`. Fused ownership is explicit in the attached
binding. Adapters must finish required attachments before checks admit the model.
Optional stages absent from an architecture and required unbound stages have
different meanings; a missing required stage must fail setup.

`resolved_ops(model)` reports retained bindings, and `verify_placed(model)` reports
unresolved slots. Checks derive execution records from those bindings and compare
their numerical identity. Inventory and inspection skip unexecuted subtrees for
execution evidence while retaining their loaded and synchronized parameters.

Reference tests explicitly pass `OpTable(mode="reference")` to placement. Production
selection does not fall back to reference arithmetic. An independent flat-table
model interpreter remains under `tests/incumbent/` for forward/backward parity.
Production components import no test oracle or runtime implementation.

The dependency direction is `models/runtimes → nn → ops → core/schema`. Operation
families receive tensors and explicit setup inputs; cache pools, process groups
and runtime objects are supplied through their appropriate component interfaces.
See [private operation table](../../../docs/op-table-redesign.md) and
[execution validation](../../../docs/contract-redesign.md) for selection and comparison details.

Primary sources: [component placement](../../nn/component.py),
[inventory and inspection](../../nn/inspect.py),
[retained operation slots](../../nn/_slots.py), and
[private resolver](../../ops/table.py).


<a id="preparation-internal-preparation-lifecycle"></a>

### Internal preparation lifecycle

```python
from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import prepare_model, materialize_stage

model = source.build_meta(raw_config)
captured = capture(model, example_args, example_kwargs)
prepared = prepare_model(source, model, captured)
stages = partition(captured, native_layer_ranges)
local = materialize_stage(
    stages[placement.pp.rank], prepared, placement,
    device=device, checkpoint=checkpoint, op_table=op_table,
)
```

1. Snapshot whole-model inventory, component configuration, logical layers,
   state declarations, OP declarations, checkpoint mapping and sharding facts.
2. Extract stages from the native logical layer assignment.
3. Clone the selected unplaced stage, preserving aliases. The original meta
   model and other extracted stages remain untouched.
4. Plan canonical tensors using actual component ownership, then apply existing
   component placement once. EP pruning retains original expert identities.
5. Verify each held parameter has a plan; allocate local storage and restore
   local tied aliases. Allocate synced buffers from their declared plans.
6. Attach lazy packing hooks, load checkpoint slices and refresh only packing
   owned by the selected stage. Reload resolves bindings against live storage.

`TensorPlanMetadata` lives in the neutral `isoexec.schema` layer. Parameter-owning
components provide `tensor_plan_metadata()` for their direct parameters and
synchronized buffers; ordinary composed models need no additional declaration.
Expert holders state their global ID/count and ETP axis. The generic collector
checks canonical identities, aliases, shape/dtype and shard axes, without a
component-class or expert-role switch. Owner-specific validation runs before
pruning. Plain holders can use the same protocol for new parameter roles. No
`lm.layers`, `.mixer`, checkpoint-family, or alternative fake V1 namespace is
required by V2. New component kinds still need their own correct tensor axes,
placement and OP contracts; writing three author files does not implement a new
distributed component.

The descriptor continues to cross worker boundaries as JSON. Stage cloning is
worker-local object copying, not pickle transport. No full source module is
registered as a hidden child of a materialized stage.


<a id="preparation-shared-storage-primitives-and-refresh-ownership"></a>

### Shared storage primitives and refresh ownership

`isoexec.storage` provides `CheckpointStore`, `localize_parameters`,
`parameter_owner`, `attach_packed_experts`, `attach_packed_proj` and
`refresh_packed_storage`. V2 uses these supported internal primitives. Existing
private names in `runtimes.parallel` remain aliases to the same implementations
for V1 consumers; there is no copied reader or localization algorithm.

`refresh_packed_storage(stage)` selects packing by module identity in the stage's
tree. An unrelated model with identical FQNs cannot fail this stage's refresh.
The stage's own packing failure propagates and leaves its execution blocked.
Scoped refresh preserves existing buffer addresses and does not advance the
global `SYNC_EPOCH`, which would otherwise authorize an unrelated model's next
forward to repack. Existing global sync calls retain their process-wide behavior;
the shared mutation epoch still detects storage rebinding.
Buffer safety checks use that owner's original buffer objects, allocations,
addresses and geometry. Allocation counters remain statistics: another owner's
valid allocation during a refresh cannot be mistaken for this owner's buffer
reallocation. Actual changes to this owner's captured buffer are still refused.


<a id="preparation-storage-snapshot-contract-for-phase-5"></a>

### Storage snapshot contract for Phase 5

The Phase 4 preparation layer exposes storage validity separately from the
Phase 5 native admission implemented in [RuntimeStage](#phase-5-native-runtime-adapters):

```python
snapshot = local.storage_snapshot()
# A native adapter must separately lower/validate its program and resources.
local.require_storage_snapshot(snapshot)
```

The worker-local `StorageSnapshot` records the owning stage, local update
generation, Tensor object/address/shape/dtype/device/stride, and current OP
binding identities. It retains identity-bearing objects and allocations while
held, preventing identity/address reuse from making a stale snapshot appear
current. Release old snapshots when their runtime program is retired. Snapshots
are not serialized and are not an assertion that native execution is admitted.

- Every `load()` invalidates old snapshots before the first checkpoint write.
  The generation counts local update attempts, including failures; it is not
  the distributed W0/W1 `weight_version` or a packing epoch.
- Loading or refresh failure leaves receipt and execution invalid. A complete
  successful reload permits issuing a new candidate snapshot.
- Direct Parameter/buffer replacement, storage rebinding, added held buffers or
  changed OP bindings also reject the previous snapshot, even outside `load()`.
- A content-only `copy_` update can reuse the graph after successful loading,
  scoped refresh and the adapter's necessary checks. Snapshot invalidation does
  not require another `torch.export` or PP partition.
- Native `RuntimeStage` shares this owner and checks snapshot validity for each
  Python executable entrypoint, including local layouts, runtime/state resources
  and capture guards. Native callers must quiesce in-flight work. Graph pointer
  retirement and distributed update acknowledgement remain Phase 6; revalidation
  alone does not authorize replay of an old CUDA graph.

Production weight updates must pass through their owning update lifecycle;
arbitrary content writes outside that lifecycle do not establish a new verified
weight version. Python view refresh alone does not validate native graph pointers.


<a id="preparation-metadata-ownership"></a>

### Metadata ownership

| Information | Owner / access |
|---|---|
| Canonical names, global shapes, held dtypes, aliases | Global `Inventory` |
| Tensor slicing / EP ownership at a placement | `PlanFacts` and `LocalSpec` |
| Numerical component settings and boundary output policy | Existing `ConfigSnapshot` and component facts |
| Native layer count before PP assignment | `ModelMetadata.layer_count` |
| Cache/state requirements before engine construction | `ModelMetadata.contract`; existing runtime projections consume it directly |
| Declared component slots before placement | Original `Component.slots` on the captured component tree |
| Actually bound OP IDs, implementations, pins and owned operations | `PreparedStage.bound_ops`, read from current `BoundOp` objects |
| Required slots awaiting native attachment | `PreparedStage.missing_ops` |

Held parameter dtype is not a substitute for compute/accumulation/output
precision. Before placement, preserve component declarations. After placement,
read actual bindings; do not infer a kernel's precision from its weight dtype.
Engine resource-dependent slots remain visibly unbound until adapter attachment.


<a id="preparation-execution-and-storage-limits"></a>

### Execution and storage limits

Local trainer stages with TP=ETP=EP=CP=1 and SP disabled can run with matching
capture inputs and bindings. PP extraction can produce multiple such stages;
tests may compose them locally through `compose_stages()`, but that helper is not
native PP scheduling or cross-rank gradient sync.

For engine placement or any distributed activation layout, storage preparation
is allowed when existing components admit that placement. Calling the raw
stage, body or head then raises **before component execution**: the native
adapter must lower and validate activation layouts, capture guards and runtime
slots. There is no public force-ready flag. This is the preparation-to-runtime
boundary, not a permanent TP/SP/PP restriction. Phase 5 now supplies that
[separate lowered runtime view](#phase-5-native-runtime-adapters); the raw preparation view stays
blocked for distributed execution.

The logical graph cannot be reused blindly: a TP head has local vocabulary
width, SP changes token ownership, and arbitrary authored reductions/views may
need different semantics. Original shape/dtype/device guards stay intact.
Phase 5 must reject an unsupported operation with its location and missing
layout contract, rather than removing guards or assuming every operation is
token-wise. Production example inputs must match the native device and capture
contract; moving parameters does not convert a CPU capture into a CUDA capture.
Standard root `input_ids` still accepts int32/int64 and canonicalizes to int64.
As with Phase 3, a direct stage call consumes canonical positional inputs from
`StagePlan`. Whole-model/root binding owns int32 normalization; Phase 5 adapters
must normalize root arguments before binding a stage.

Registered meta buffers require a value source: declare them in
`synced_buffers()` and the weight map. An undeclared meta buffer fails with its
name and the required fix, rather than receiving uninitialized bytes. Already
initialized local buffers are preserved by the low-level materializer, but the
current `ModelSource.build_meta()` contract still requires registered buffers
to be meta. Runtime scratch/cache initialization belongs to the later adapter.
Buffers created by lazy packing hooks remain owned by those existing hooks.
Shared aliases involving a synchronized buffer require a future canonical buffer
contract and are refused; parameter/buffer aliases are refused as well.

Ties within one stage retain the same Parameter object. Ties across PP stages
share a canonical name and load the same checkpoint slices, but have separate
local storage. Phase 6's installed native binding and synchronized receiver
handle cross-stage gradients and updates; local equality is not proof of that
protocol. See [synchronization](#phase-6-ownership-and-synchronization).

Phase 5 Megatron now refuses training for any canonical parameter consumed by
multiple PP stages, even if frozen. Partition still represents the graph and
projects those consumer facts to local StagePlans. Static eval replicas may use
their initial consistent load, but an owner-level generation anchor prevents
local updates/reloads from being re-admitted through old or fresh runtime views.
Same-stage ties and PP1 reload remain supported. See [ownership admission](#phase-5-native-runtime-adapters)
for the explicit boundary. These guards remain when the actual Phase 6 binding
is absent; the partitioner never fabricates native readiness.

Primary sources: [preparation](prepare.py), [tensor facts](sharding.py),
[checkpoint loading](weights.py), [metadata](metadata.py),
[common shard arithmetic](../../runtimes/parallel.py), and
[PyTorch Module.to_empty](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html#torch.nn.Module.to_empty).


<a id="checkpoint-mappings-and-local-recipes"></a>

## Checkpoint mappings and local weight recipes


The author's `weight.py` defines `weight_map(model) -> WeightMap` for the complete,
unplaced `nn.Module`. Map every canonical parameter and synchronized buffer
exactly once. Tied aliases share their canonical entry. IsoExec selects held
destinations after PP/EP placement and validates all declared checkpoint keys,
including sources that the current rank does not read.


<a id="weights-existing-mappings"></a>

### Existing mappings

```python
from isoexec.models.v2 import WeightMap, WeightRef

def weight_map(model):
    return WeightMap({
        "embed.weight": "checkpoint.embedding",
        "projection": WeightRef("checkpoint.transposed", lambda x: x.T),
    })
```

A string reads the existing local slice directly. A `WeightRef` transform gets
a private **full CPU copy**, returns the full logical tensor, and is followed
by `LocalSpec.slice()`. This compatible fallback supports existing transforms;
its temporary memory scales with the full source tensor. In-place writes,
including `.data` and views, cannot contaminate another target sharing its key.


<a id="weights-read-only-the-required-local-pieces"></a>

### Read only the required local pieces

`WeightRecipe` separates metadata planning from the local transform:

```python
WeightRecipe(
    sources=("source_a", "source_b"),
    read_plan=plan_reads,       # (LocalSpec, source_shapes) -> tuple[SourceSlice, ...]
    build_local=build_tensor,  # (tuple[Tensor, ...], LocalSpec) -> local Tensor
)
```

`sources` declares complete key dependencies. `read_plan` receives an immutable
mapping of global source shapes and the existing `LocalSpec`, including its
ordered shard ranges. It returns bounded rectangular `SourceSlice(key, index)`
reads. All indices are validated before any tensor read. Each read is copied
into private CPU storage before `build_local` runs; the callback can mutate it.
The result must have `spec.local_shape`. The loader casts it to the declared held
dtype and copies it once into the existing destination storage.
Source reads and author callbacks run inside an explicit CPU device context,
including when a native engine's loader has entered `torch.device("cuda")`.
The caller's device context is restored afterward; destination placement is
selected explicitly for the final copy.

Built-in helpers handle replicated or dim-0-sharded tensors, including multiple
ordered ranges:

```python
from isoexec.models.v2 import WeightMap, concatenate_rows, select_rows, select_interleaved_rows

def weight_map(model):
    return WeightMap({
        # N checkpoint keys -> one logical tensor, projected onto local rows.
        "packed_projection": concatenate_rows(("q", "k", "v")),
        # A shared source key -> several independent logical targets.
        "query": select_rows("qkv", offset=0, count=128),
        "key": select_rows("qkv", offset=128, count=64),
        "value": select_rows("qkv", offset=192, count=64),
        # Source layout [group, part, width, ...], flattened on dim 0.
        "gate": select_interleaved_rows("pairs", groups=8, width=16, parts=2, part=1),
    })
```

Other layouts use the same small contract. For example, a transposed checkpoint
source can serve a destination sharded on dim 1 without reading its full value:

```python
import torch
from isoexec.models.v2 import SourceSlice, WeightRecipe

def transpose_reads(spec, shapes):
    if spec.dim != 1 or shapes["transposed"] != tuple(reversed(spec.full_shape)):
        raise ValueError("This recipe requires the declared transposed dim-1 layout")
    return tuple(SourceSlice("transposed", (slice(lo, hi), slice(None)))
                 for lo, hi in spec.ranges)

def transpose_local(parts, spec):
    return torch.cat(parts, dim=0).T.contiguous()

recipe = WeightRecipe(("transposed",), transpose_reads, transpose_local)
```

Planning the minimum reads is the author's responsibility; IsoExec does not
infer arbitrary transform dependencies. These recipes admit ordinary
BF16/FP16/FP32 source, result and destination tensors. Encoded/quantized storage
requires a separate storage contract and fails here. Invalid plans, shapes or
dtypes raise an error naming the canonical destination. A failed load may have
copied earlier destinations; the existing stage lifecycle blocks execution
until a complete successful reload.

Recipes do not change physical packing, native distributed operations or weight
sync. Checkpoint byte hashing and before/after file checks remain unchanged;
an HF commit ID alone does not replace verification of the actual local bytes.
Projected read counts measure requested tensor elements, not physical disk I/O.


<a id="phase-5-native-runtime-adapters"></a>

## Phase 5: native runtime adapters


Phase 5 connects generated stage programs to Megatron and vLLM. The adapters
execute the authored dataflow and the original component/OpTable bindings.
They do not construct a native replacement model or a V1 EngineSurface.
CPU results establish the local contracts described below; native scheduling,
CUDA kernels, collectives and graph replay still require qualification.


<a id="runtime-construction-and-input-ownership"></a>

### Construction and input ownership

An explicit `ModelSource` selects V2 before the V1 configuration loader:

```python
import isoexec
from isoexec.models.v2 import ModelSource

source = ModelSource("my_models.demo")
model = isoexec.build(
    source, host="megatron", placement=trainer_placement,
    raw_config=raw_model_config, checkpoint=checkpoint, device="cuda",
)
engine_kwargs = isoexec.register(
    "vllm", model=source, raw_config=raw_model_config,
    checkpoint=checkpoint, placement=engine_placement,
    engine_kwargs={"max_num_batched_tokens": 4096},
)
```

The placements carry the existing native process groups and independent trainer
and engine axes. `build()` also accepts the eager trainer host with PP=1.
V1, SGLang and FSDP consumers retain their existing routes. SkyRL's source/YAML
selection and the built-in Qwen package remain Phase 7.

`build()` returns the model; the serving framework constructs its own model
using the kwargs returned by `register()`. Worker settings carry the source's
JSON descriptor and separate raw configuration in `additional_config.isoexec`.
No live source module, graph, Parameter or capture Tensor is transported there.

The shared `text_inputs()` provider describes packed one-dimensional token IDs
and `SequenceContext`. It supplies `CaptureInputs.seq` when the authored forward
omits `seq`; existing explicit-seq forwards keep their original arguments.
IDs accept int32/int64
and normalize to int64; the root IDs and `seq.input_ids` share the same Tensor.
Host `max_q`/`max_kv`, packed offsets, positions, devices, optional fields and
dynamic constraints retain their own contracts. Trainer and engine profiles
differ deliberately in CPU offset availability. Declared MRoPE components use
three position axes for text, without inspecting a model-family name.

Native root ownership travels with `CaptureInputs.root_layouts`. The standard
trainer provider declares token IDs and positions CP-local, positions on their
last dimension, and global device/host cumulative offsets. Guarded repeated
Tensor references inherit the same declaration; conflicting alias locality or
token axes fail capture. This input contract belongs to the runtime adapter,
so standard model authors still write only their three files. Generic CP inputs
without a complete tensor-leaf contract fail with the missing paths and a request
for explicit native `RootTensorLayout` declarations.

CP locality is separate from SP sequence-stream ownership: integer token IDs do
not become TP-scattered activations merely because CP owns local token rows.
Layout analysis starts at the declared roots, including their guarded aliases,
so unsupported token-mixing work before embedding refuses before execution.
Global sequence metadata remains global. Exact functional rules validate the
declared axis, broadcasts and dimensions preceding it; an unsupported axis move
is refused rather than guessed from an equal dimension size.

Extra required roots need explicit `CaptureInputs` from
`isoexec.model.v2.text`, passed as `capture_inputs=` to `build()`. The provider
does not invent their shape or dtype. Native adapters currently bind the
standard text roots; another root convention needs an adapter that supplies it.

Capture projects meta parameters/buffers and inputs onto one logical-device
FakeTensor mode on an isolated clone. It allocates no dummy model weights and
does not change the source. Export sees flat Tensor/scalar leaves and the
original root structure is reconstructed internally, retaining the actual input
guard and alias contract. `torch.export` plus functionalization remains the
selected frontend because activation `+=` must preserve later alias/view reads.


<a id="runtime-shared-execution-and-layout-admission"></a>

### Shared execution and layout admission

The implementation separates provenance, semantic analysis and graph rewriting:

```text
Captured graph
  -> dataflow.py: generic provenance before PP cuts
  -> PreparedStage + placement
  -> analysis.py using layout_rules.py: read-only semantic checks
  -> immutable LoweringPlan
  -> lowering.py: mechanical graph rewrite
  -> RuntimeStage: binding, admission and execution lifecycle
```

Components declare a closed `TokenLayoutContract` with a `TokenLayoutEffect`
and token axis. Existing components preserve axis 0; unsupported declarations
or axes fail during analysis, before kernel execution. This is internal metadata,
not another author file. The neutral annotation no longer imports runtime code
from the partitioner.

Functional rules use exact ATen overloads and shared geometry-checked handlers.
Tags select pointwise/reduction candidates; they do not bypass broadcast, token
axis or reduction-dimension validation. Analysis records movement, scalar
recipes, output checks and canonical gradient contributions in frozen records.
The rewrite emits those actions without re-deciding layout or gradient policy.
OpTable still owns numerical bindings and existing Seams own communication.

The rewrite records an immutable logical-value to executable-node name mapping.
PP boundary schemas retain logical names while FX can rename validation or
movement nodes. Trainer wire ownership and engine nonfinal gathers resolve that
mapping; split-head inputs use the actual executable names through the same
required-layout lookup. Missing required layout metadata refuses execution
instead of silently treating a sharded value as replicated. Mode profiles keep
their own mapping and do not change the native PP payload names.

`RuntimeStage` owns a lowered execution view over `PreparedStage`; component
objects and their live parameters are shared, and the complete original source
is not registered as a hidden child. Its stage/body/head entrypoints preserve
the original dataflow and verify storage admission before component execution.

Logical shape metadata is retained separately from physical TP/SP layouts.
Parameterless movement components bind the existing scatter/gather seams, so
their actual OP identities remain visible. Decoder components consume the
supported placed layout; the embedding-to-SP transition is inserted once.
Engine PP wires reconstruct full token rows and scatter again locally when
needed. Trainer PP wires retain the admitted local stream layout.

Ordinary token-wise operations, aligned broadcasts, non-token reductions and
token-preserving views can retain SP. Token mixing, unsupported view geometry,
unknown component layout contracts and functional use of an uncommunicated
parameter shard fail with the operation/module location. Replicated parameter
gradient ownership is checked across every use of the canonical Parameter,
including component and functional contributions. A native finalizer cannot
apply one TP reduction to both partial and already-complete contributions;
that mixture is refused with the exact uses. PRESERVE components propagate
provenance until consumers determine ownership: a broadcast norm can receive
partial gradients, while a scattered full-token norm uses the existing complete
adjoint. Lifted parameters/buffers/constants retain export Tensor metadata so
layout analysis sees their operands and inserts needed scatters. CP likewise uses existing
component semantics; unsupported authored operations get a specific diagnostic.
No singleton-only V2 axis policy replaces component/native admission.

Gradient liveness is derived from the complete author graph before PP cuts.
Tuple/list selections use exact ATen output-adjoint rules: integer indices and
native normalization saved statistics have no adjoint, and detach/factory
operations stop provenance. An unknown selected floating auxiliary output is
reported at native trainer TP admission; it does not make PP partitioning or
ordinary TP1 execution invalid. Only resolved partial contributions enable
`reduce_grad_over_tp`; complete-only uses do not inherit a detached component's
SUM declaration. SP classification still follows physical token ownership.
The Megatron host binds its training profile's policy before native finalizer
construction. Evaluation does not rewrite that cached Parameter set, and adding
a different training policy later refuses before changing model mode.

Pure scalar shape cuts use root metadata recipes and are recomputed locally.
They are not transported as detached activation tensors. Data-dependent or
unbacked scalars without such a recipe are refused. Global root dimensions
remain global when used as numerical data; physical local dimensions are used
only for the admitted layout transformation.


<a id="runtime-megatron-producer-and-consumer"></a>

### Megatron producer and consumer

The V2 host constructs a real `TransformerConfig` carrier from global model
metadata, uses native layer-count/offset functions, then partitions the captured
graph. The carrier does not create native TransformerLayers. Current assignment
support is a contiguous native PP cover; VPP/custom chunks need an explicit
native chunk-assignment contract.

`V2MegatronModel` implements native `set_input_tensor` and packed THD forwarding.
Non-final stages pack all live boundary tensors into one differentiable
`[stream_tokens, 1, feature_width]` envelope. Values must have the same token
extent and carrier dtype, with fixed trailing dimensions and a compatible wire
layout. Native variable-length shape exchange carries the true feature width;
it is not assumed equal to `config.hidden_size`. The next stage splits the
features back into the original named values, preserving autograd edges.
Incompatible cuts raise `PP_BOUNDARY_UNSUPPORTED` with the values and remedy.

The terminal authored LMHead returns local vocabulary logits. Padded TP shards
keep equal physical width and mask columns beyond the logical vocabulary before
the existing trainer logprob helpers consume them. Whole-stage native reentrant
checkpointing preserves the stage parameters' gradients, including a first
stage whose model inputs are integer IDs.

Native DDP/optimizer construction reuses the existing wrapper. A generic
`requires_packed_root_inputs` carrier capability is read at SkyRL's two packed
preprocessing call sites so later PP ranks also receive real packed token roots.
Both callers share SkyRL's generic `should_pack_root_inputs()` helper. It reads
the same model carrier capability, defaults missing capabilities to False and
preserves legacy first-stage and vision-language behavior. CPU seam tests call
the real config accessor and packed preprocessor with native groups/types stubbed;
they establish packed IDs/metadata, not native scheduling or collectives.
Other wrapper edits make its existing native/Optional types explicit for the
whole-file basedpyright gate. Model-source/YAML configuration is not added here.


<a id="runtime-cross-stage-parameter-ownership-admission"></a>

#### Cross-stage parameter ownership admission

The partitioner records each local stage's `cross_stage_parameters` from the
completed global parameter consumer map. These immutable canonical-name/stage
pairs describe consumers, not gradient or emission ownership. Buffers are
excluded; ordinary TP replication does not become a cross-PP consumer fact.
Partition still represents such graphs and does not apply training policy.

Phase 6 carries topology-independent CanonicalTensorOwnership plus partition-local
PlacementEmissionPlan facts, and installs canonical ParameterSync over NativeOptimizerBinding
before releasing cross-stage training admission. Pending construction is not
readiness: native DDP, optimizer groups, replica values and gradient storage must
be validated. Without that binding, the generic Phase 5 refusal remains, including
frozen parameters. See [synchronization](#phase-6-ownership-and-synchronization).

Cross-stage replicas may run static eval from their initial consistent checkpoint
load. First successful eval admission anchors the prepared owner's generation.
Without synchronization, runtime storage updates refuse before writes; direct owner reloads revoke the
snapshot and cannot be locally re-admitted, even through a fresh runtime view.
Same-generation revalidation is allowed. PP1 reload is unaffected. Initial load
consistency still relies on the same checkpoint/source contract; these local
guards are not a distributed acknowledgement or mutable-version protocol.
Arbitrary raw Parameter writes outside the owning lifecycle are unsupported.

Local graph/RuntimeStage composition can serve as a mathematical gradient oracle.
Manually summing canonical contributions does not demonstrate native tied-gradient
collectives and cannot bypass the production Megatron gate.


<a id="runtime-canonical-emission-names"></a>

#### Canonical emission names

`api.names()` finds a `WeightEmissionHost` through framework wrappers before
unwrapping to its logical module. V2 hosts use actual held TensorBindings and
global Inventory tie declarations: only the declared tie owner emits its
canonical name, aliases do not, and buffers are excluded. Generic cross-stage
parameters use the explicit first-consumer policy only after synchronization
installation; otherwise they refuse. Physical holders are not automatically emission owners.

The original V1 cfg/ties path is unchanged. V2 stages gain no synthetic `.cfg`.
This protocol enumerates names only. CanonicalTransfer and the synchronized
receiver separately provide bounded byte transport and version acknowledgement.


<a id="runtime-vllm-producer-and-consumer"></a>

### vLLM producer and consumer

V2 registration installs independent dense/hybrid wrapper classes and the
existing custom loader. Pre-instance GDN shape/dtype queries use the same global
ModelContract. Resource binding follows original StateRef FQNs and live storage
callbacks; attention/recurrent cache modules own only their native resources.
Construction failure and close remove only that owner's registrations.

The plugin is the sole class-installation owner for API registration and fresh
workers. Repeated successful same-process installation is idempotent. Both the
plugin and worker bootstrap publish installed flags only after complete success,
so a failed attempt propagates and a later invocation retries rather than
returning kwargs backed by incomplete registrations.

Each non-final stage returns `IntermediateTensors` containing named live tensor
values and canonical root token IDs. vLLM allocation/selection requires each
field to retain the scheduled token dimension and fixed trailing dimensions.
The final body returns one terminal-head Tensor for the runner's row selection;
`compute_logits()` calls the original head once on those rows. Vocabulary shards
are gathered before the original logical-vocabulary trim. Sampled rows are
already replicated and are not gathered a second time across the token axis.

TP, PP, engine DP, SP and supported component EP settings retain their values.
The current cache providers require BF16, CUSTOM attention, raw logprobs and the
existing runner/backend envelope; incompatible native options fail explicitly.
Text-only execution requires token IDs, not native prompt embeddings. Admission
of a configuration is not proof that its distributed native execution succeeds.


<a id="runtime-pre-instance-facts-cache"></a>

#### Pre-instance facts cache

Registration classification and native state shape/dtype queries share a
process-local cache of immutable `PreInstanceFacts`: portable state/OP contract,
layer count, declaration digest and capture profile. It retains neither
`ModelMetadata`'s mutable containers nor model/Tensor/GraphModule/native resource
objects. Cache misses still perform complete capture and validation; worker-local
CUDA execution capture is independent and unchanged.

Keys preserve the raw configuration's mapping order and Python types, plus the
source descriptor, input profile/bounds and ambient capture modes/defaults.
Native ranks, process groups, TP, convolution layout and min-pages policy are not
cache keys; cache-specific projections apply those after reading global facts.
The bound is eight entries. One miss lock prevents concurrent duplicate export,
failed attempts publish nothing, and fork resets both facts and lock.

Author code/dependencies and construction-affecting process setup remain fixed
during a process lifetime; changing them requires clearing the private cache
at a quiescent boundary or restarting. Package name
and declaration digest are not source-code fingerprints. This cache does not
establish cross-worker identity/version agreement. The pinned default-device
inspection reads metadata only and bypasses reuse if it cannot resolve the
context; lookup does not initialize CUDA.


<a id="runtime-storage-and-failure-lifecycle"></a>

### Storage and failure lifecycle

The construction factory performs final admission once, after the adapter has
completed native setup and validated its calling convention. Later DDP and
optimizer storage transitions still require fresh admission; they are actual
updates rather than repeated initial construction.

Admission requires complete loading, matching local shape/dtype/layout and
aliases, unchanged captured component facts/mode/trainability, executable OP slots, and native
resource attachment. Metadata-only abstract bindings cannot execute. Packing is
prepared before taking the snapshot, so first execution does not change held
buffer identities unexpectedly.

Changing a Parameter's `requires_grad` requires rebuilding the captured gradient
contract; revalidation cannot silently turn a frozen path into an unexamined
partial-gradient path. Direct root Tensor references in executable programs must
also match the authoritative prepared owner, as must authored module references.
Replacing such a Parameter/buffer or a separately held root module
requires rebuilding the runtime view; a fresh owner snapshot cannot endorse an
old program's copied root reference. The same check rejects replacement through
the execution view rather than the prepared owner.

`RuntimeStage.storage_update()` revokes the shared owner's admission before a
quiescent storage transition, refreshes only that owner's packing, validates the
result and issues a fresh snapshot on success. DDP bucket ownership retires
stale packing aliases without rebinding foreign parameter storage. Failure
leaves all old views blocked until complete reload; a sibling view is never
silently re-admitted. Native callers must quiesce in-flight execution. Optimizer
completion runs after the framework's step and requires quiescence throughout
the step; it does not retroactively fence earlier writes. Phase 6's optimizer
entrypoint instead wraps the actual native step and completion in one transaction.

Megatron releases packing through
`isoexec.storage.release_packing_to_storage_owner()`. The storage facade uses
existing projection/MoE provider APIs and architecture dispatch. Scoped prepare
and refresh also resolve through the existing facade. The same bookkeeping
module, mutation/sync epochs, allocator and hooks remain shared; no state is
copied and no new accelerator support follows from this API cleanup.

`revalidate()` establishes Python-entrypoint admission only. It does not retire
or recapture a native CUDA graph that holds old pointers, and replay bypasses
Python guards. Storage rebinding therefore cannot authorize reuse of such a
graph. Native graph retirement/reapply and distributed version acknowledgement
use the Phase 6 synchronization owner. Stable-copy native updates preserve
addresses; pointer/layout changes fail before writes and require a new native
graph lifecycle. Content-only scoped updates do not themselves attest W0/W1.


<a id="runtime-remaining-integration-and-proof"></a>

### Remaining integration and proof

Phase 6 implements the ownership, transport and transaction contracts described
in [[synchronization](#phase-6-ownership-and-synchronization)](#phase-6-ownership-and-synchronization). Direct source-less CPU fixtures retain
their guards. Source/CPU evidence does not qualify native gradient, transport,
allocator or CUDA replay behavior. Cross-PP checkpoint equality is not a gradient
synchronization proof.

Qwen3.5-0.8B V1/V2 PP1 and PP2 native Modal runs completed, each with W0
comparison, one optimizer update and W1 comparison. See the
[qualification snapshot](#skyrl-native-qualification-snapshot)
for the exact source/runtime/hardware scope and remaining W1 bitwise differences.
PP4 and larger-model native qualification are deferred. CPU adapter analogues
alone do not qualify native PP, DDP, collectives or CUDA graph replay.

Primary implementation sources: [public construction](build.py),
[text inputs](text.py), [pure analysis](analysis.py),
[functional rules](layout_rules.py), [mechanical rewrite](lowering.py),
[admission](runtime.py),
[metadata recipes](values.py), [Megatron adapter](../../runtimes/megatron/v2.py),
[vLLM adapter](../../runtimes/vllm/v2.py),
[pre-instance cache](../../runtimes/vllm/preinstance.py), and
[PyTorch export functionalization](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export.html).


<a id="phase-6-ownership-and-synchronization"></a>

## Phase 6: ownership and synchronization


Phase 6 connects the authored graph to existing Megatron gradient/optimizer
owners and SkyRL IPC/NCCL transports. Authors still provide only `config.py`,
`model.py`, and `weight.py`; no rank-specific tensor names, sharder or stage
definitions are required. V1 EngineSurface and the other runtime routes remain.


<a id="synchronization-canonical-ownership"></a>

### Canonical ownership

Partitioning derives immutable `CanonicalTensorOwnership` records from the
unpartitioned Inventory. The authored canonical name or declared tie owner is
the logical owner; changing PP never changes that identity. For every consumed
tensor, `PlacementEmissionPlan.tensor` references the corresponding record, and
every StagePlan carries the same emission plans assigning consumer stages,
local aliases and one physical emitter for this partition. A held declared tie
owner wins; named explicit owners must identify exactly one held consumer,
otherwise partitioning fails. Implicit sharing may use `first_consumer` for the
emitter only. Nonconsumer stages retain the emission plans so native collectives
follow the same schedule. Inactive checkpoint-only tensors retain logical
identity in the global Inventory without a fabricated physical emitter.

Name emission and byte transfer have separate structural host protocols.
`CanonicalTransfer` preserves the host through framework wrappers, reuses
existing LocalSpec slicing/assembly and PP gathering, and yields bounded
streams. Every receiver holds all of its declared aliases even when it emits
none. Parameters, frozen parameters, and declared synchronized buffers are
included. EP recutting uses declared expert metadata rather than module-name
patterns. `TransferPlan` combines emission ownership and source/destination
LocalSpec to record reuse, slicing, TP/ETP gather or EP exchange before execution.
The native wire planner declares transport capabilities and the fallback reason.
Every full-stream fallback, including dense transfer, requires a qualified
uniform collective schedule. External full providers replace TP/ETP reconstruction
and do not depend on unrelated initialized native groups; EP exchange retains
its separate existing native qualification. Plans contain only executed actions,
not fabricated or unused physical routing metadata.
The current SkyRL EP transport has no qualified expert-shard routing schedule;
it therefore uses the uniform full logical tensor stream and existing collectives.
This is a qualified correctness fallback, not efficient frontier-MoE resharding.
Exact cross-EP producer/receiver routing requires a separately qualified native
transport implementation; an alternative capability flag alone is not support.


<a id="synchronization-native-trainer-installation"></a>

### Native trainer installation

`build_source()` prepares a pending ParameterSync when cross-stage parameters
exist. The host cannot execute until native DDP and optimizer installation
complete. Replica flags are installed before optimizer construction. Actual
optimizer groups and initialized replica values must agree; alias-dependent
optimizer settings are not silently normalized.

Canonical `ParameterSync` depends only on `NativeOptimizerBinding`: gradient and
master images, statistics ownership, optimizer options, native finalization,
copy-back attestation and installed-resource lifetime. The Megatron adapter owns
its private master maps, bucket fields, `main_grad`/`main_param`, replica flags
and forced all-reduce details. The generic algorithm does not inspect native
optimizer representation. A second binding must satisfy the same complete-gradient
and master-image contracts; implementing the protocol does not qualify its backend.

The existing native finalizer runs once. Shared replicas require full native DP
reduction, including overlapping backward hooks, before existing TP/SP reduction
and the canonical PP SUM. Nonconsumer ranks contribute zeros in the same global
schedule. `main_grad` storage is preserved. Native embedding-only PP reduction
is disabled for this generic path to avoid reducing a tied parameter twice.

`shared` replica flags keep duplicate parameters out of native gradient norms.
The actual native optimizer updates every replica. Afterwards both model values
and FP32 master parameters must agree; broadcasting BF16 parameters cannot hide
a divergent optimizer master. Multiple distributed optimizer instances are
refused for cross-PP sharing because their native inter-instance reduction does
not supply the required complete gradients.

After native copy/gather completion, `parameter_sync.after_step()` verifies the
model values, replicas and FP32 masters that belong to its cross-stage ownership
records. The V2 optimizer path otherwise trusts native optimizer copyback and does
not run the global `copyback_errors()` check after every update. IsoExec therefore
does not guarantee per-step detection when an ordinary parameter's authoritative
FP32 master changes but its live model storage stays stale. A configuration with
no installed `ParameterSync` has no post-step master-to-model attestation.
Unsupported precision-aware, quantized or stochastic-copy policies still refuse
before writes. Native copyback and parameter gather completion remain the
optimizer's responsibility; the retained cross-stage checks never repair stale
model weights silently.

Storage transition preparation and readiness publication are separate. While
every owner remains `UPDATING`, once-only local preparation finishes packing,
admission, storage snapshots and binding reads. Native optimizer, residency and
already-synchronized DDP wrapping callers prepare all local owners, then exchange
errors through the actual execution-owner groups before any owner publishes
`READY`. Context exits publish only previously prepared facts. A failed local
preparation is retained rather than retried during cleanup; every affected owner
stays blocked. Initial model construction retains its separate startup admission.

Copy-policy and copy-back failures use explicitly supplied native DDP `tp_group`,
`pp_group` and `dp_cp_group` lifecycle owners. Gradient-statistics groups retain
their mathematical purpose: a non-distributed optimizer's model-parallel norm
group does not prove DP lifecycle coverage. Missing execution-owner groups refuse
actionably; there is no fallback to singleton statistics groups. Recoverable
agreement assumes intact admitted groups and quiescent owners, and does not claim
recovery from process loss or a broken CUDA/communication context.

Residency explicitly supports existing bare native reference/inference hosts
with no optimizer. Those hosts own `pg_collection.tp`, `pp` and `dp_cp`, while
training DDP owns its separate `tp_group`, `pp_group` and `dp_cp_group` fields.
The native adapter resolves the selected owner role and checks all required
groups and local membership before storage transfer begins. It does not create
a fake DDP wrapper, infer global groups, or reuse norm-statistics communicators.
Optimizer-update callers still require their actual DDP owner.

Canonical validation may itself communicate only within one PP subgroup.
Before-step refusals are therefore collected and exchanged across the actual
execution mesh before any rank can enter an optimizer write. The same mesh
agreement follows canonical post-step and residency-refresh validation before
local commit preparation/publication. A PP-local refusal cannot leave unrelated
TP peers ready to write or waiting at the following execution collective.

The SkyRL optimizer entrypoint fences **before** `strategy.optimizer_step()`.
It drains native copy/gather completion and verifies replicas before source
execution/export becomes ready. A post-step callback alone is insufficient.
Trusted trainer offload/onload uses a separate residency transaction. The native
owner is responsible for preserving model and optimizer values; V2 does not hash
their contents before and after every transfer. Residency retains execution
blocking, pending gradient preservation, binding/admission validation and
distributed failure agreement. An offloaded owner cannot execute or export.
Rebinding native gradient storage requires the installed owner authority;
arbitrary replacement followed by `admit()` remains invalid. This does not change
V1 residency auditing or the sender/receiver weight-transfer digest checks.

Trainer weight reload after optimizer construction is explicitly refused until
an optimizer-master-aware reload contract exists. Eager PP1 supports complete,
strict canonical reloads. This restriction does not disable native optimizer
steps or any supported placement axis.


<a id="synchronization-definition-and-checkpoint-identity"></a>

### Definition and checkpoint identity

`DefinitionIdentity` factors installed author-package bytes, normalized semantic
graph, component implementation, and module-level dependency artifacts. The package
digest includes helpers beyond the three role files, with stable relative names
and cache exclusion. Semantic identity includes normalized authored operations
and constants, logical layer mapping, state declarations, semantic input
dtype/rank contracts and global declarations. Component forward source remains
separate from the semantic graph.
Lifted immutable Tensor constants include their actual bytes. Source package or
ConfigSnapshot alone is insufficient: changing an arithmetic coefficient or
constant must change identity even when OP bindings remain identical.

Capture guards, native movement, and device indices are excluded from this
shared definition identity. Trainer/engine profiles retain their own exact
export guards; native CPU offset convenience does not change logical sequence
semantics. Standard token IDs accept int32/int64 and normalize to int64. Other
Tensor inputs retain exact dtype/rank identity.

Initial safetensors artifacts receive a streaming content fingerprint with a
1 MiB read buffer and file-change checks. Absolute checkpoint paths are excluded;
artifact names/content are retained. This is an artifact identity, not a proof
that differently packaged checkpoints are logically equivalent. CheckState and
the PP census require the same initial fingerprint. Subsequent versions use
canonical emitted/applied byte digests instead of claiming that the initial
checkpoint still describes updated weights.

Existing numerical recipe/twin-class checks, toolchain checks and OP engagement
remain independent. Precision records use held weight dtypes, component boundary
output dtypes, actual activation policy, and the qualified MM recipe identity.
Placement-scoped movement cannot invent authored-call coverage. The full PP
census covers every authored component occurrence once, including repeated
stateless calls. Dependency provenance covers unconditional module-level imports and actual
module/imported callable bindings. Conditional primitive imports and arbitrary
dynamic or transitive Python import closure are not claimed. Ambient loaded
modules never turn unexecuted type-only imports into dependencies. Immutable wheel RECORD
manifests identify installed distribution artifacts; local/editable dependencies
use package bytes. RECORD provenance assumes installed wheels are immutable and
does not attest arbitrary edits to their live files. Native dependency/toolchain
and recipe checks remain independent. The compatibility wire key `source_identity`
contains the composite DefinitionIdentity digest; peers also compare the factor
manifest. This is scoped definition provenance, not a claim to fingerprint an
entire running process or prove numerical equivalence.


<a id="synchronization-inference-update-transaction"></a>

### Inference update transaction

```
READY -> UPDATING -> APPLIED -> VERIFIED -> READY
            |           |          |
            +-----------+----------+----> FAILED (execution blocked)
```

Application is not readiness. The receiver validates the source/version,
canonical stream coverage, all held aliases, and source/applied byte digests.
It copies into existing storage and refreshes only the current owner's packing.
Native object/address/shape/dtype/stride assumptions must remain stable; an
unsafe replacement fails before writes and requires a new native graph/storage
lifecycle. Python revalidation does not retire or rebuild a CUDA graph.

Weight-byte auditing uses `isoexec/weights/2`, replacing the former integer
checksum. Each 32-byte leaf is SHA-256 over `isoexec/tensor-bytes/2\0`, an
eight-byte big-endian metadata length, UTF-8 JSON metadata, then actual tensor
bytes in logical C order. Metadata has sorted keys and compact separators;
`name`, `dtype`, `shape`, `nbytes`, `order="C"`, and host `byteorder` are included.
The root hashes `isoexec/weights/2\0`, an eight-byte big-endian leaf count, and
the leaves sorted by canonical name. Tensor arrival order, storage strides,
offsets and chunk boundaries do not change the digest. Empty tensors retain
their metadata identity; NaN payloads and signed-zero bits remain distinct.

The wire root remains 32 bytes (64 hexadecimal characters); public tensor
leaves are now 32 bytes rather than 16. Mixed-schema peers refuse a digest
mismatch with no legacy-checksum fallback; all participating processes must
be rebuilt together. Cross-endian peers also disagree explicitly. V2 local
copy attestation directly compares byte views while source data is available,
and retains a pre-copy cryptographic witness even if the incoming view aliases
destination storage. Finish audits use the retained SHA-256 leaves.

V2 post-wake verification does not rehash weights. A stale sleep backup
overwriting newly synchronized bytes is a sleep/wake ordering hazard, and the
framework owns that order: `wake(weights) -> weight sync -> wake(kv_cache)`.
After wake the receiver checks held tensor/alias identity and the native pointer
layout, then returns the receipt whose digest was verified at apply. This
intentionally drops a byte-level read-back; regression and qualification tests
cover the transfer and runtime behavior instead. This does not change the V1
post-wake witness check or the sender/receiver weight-transfer digest checks.

Hashing reads every audited device byte to the CPU in at most 4 MiB pieces,
including non-contiguous column slices; it never flattens/copies a full large
tensor first. This bounds staging memory but introduces CPU hashing, D2H
traffic and synchronization costs. It is a correctness implementation, not a
claim of the old GPU checksum's throughput. CUDA cost still requires measurement.

SkyRL owns server fan-out, pause/resume, weight transfer and waiting for RPC
completion. Its adapter parses the framework `body/results` envelope and pins a
native `ParticipantManifest` for sleep/wake and final response coverage:
independent expected RPC slots and immutable `(server, process ID, GPU UUID,
slot, named coordinates)` members. This validates replies from the
framework-owned operation; it is not an IsoExec permit or a second transaction.
The vLLM 0.28 adapter projects actual executor slots and initialized WORLD/group
membership without deriving EP rank, TP-times-PP worker count or
one-DP-rank-per-server packing. Actual trainer completion receipts supply the
source run/version and emitted digest; a cache-salt counter is not substituted
for that version.

The production order is:

1. Pause generation; gate every execution owner UPDATING before memory changes.
   Use the native Executor to sleep before trainer onload, then wake weights.
2. Run the existing sender. Each receiver checks its complete canonical stream,
   copies in place, and remains locally APPLIED.
3. Restore KV memory without resuming scheduling.
4. Await prefix-cache reset on every server; check held tensor/alias identity
   without rehashing weights. The same worker RPC runs `runtime.revalidate()`,
   records the applied digest/version, and changes VERIFIED to READY locally.
5. Each EngineCore requires every native worker reply to identify one READY
   source version before setting and reading back its native weight version.
6. SkyRL waits for every server reply. The adapter checks response coverage and
   producer digests, then SkyRL resumes generation and advances the cache salt.

No worker waits for another worker's permit. Independent engines can share
coordinates; the final response check still uses server, process ID, slot, GPU
UUID and numerical coordinates so a missing or foreign reply cannot be counted.
Failure aborts reachable local receivers and leaves generation paused; a failed
receiver remains FAILED and cannot execute even if framework cleanup later
attempts to resume.

V2 residency policy consumes `NativeResidencyOwner`; all EngineCore patching and
private Executor fields live in the version-specific vLLM 0.28.0 adapter. Reserved
RPCs refuse other versions; ordinary V1 RPCs retain their existing path. V2 routes
sleep/wake through native Executor. This preserves worker
buffer/GDN hooks and executor `sleeping_tags`/`is_sleeping` bookkeeping. Native
vLLM `EngineCore.wake_up()`
may resume scheduling when the last memory pool returns, which would precede
local completion unless the framework retains its pause. Failure aborts all reachable receivers and leaves generation
paused; it never rolls partially written weights back or resumes in `finally`.
Recovery requires a complete new stream. A failed weights-only wake first
completes the remaining native wake while gated, then sleeps afresh; native
Executor.sleep would otherwise skip a partially sleeping owner. V2 admits the existing IPC/NCCL path;
native RDT/delta reload requires another receiver contract and is refused.

The residency owner declares its managed resource set. Generic policy receives
an opaque, already-validated sleep request or declared wake resource names;
it contains no vLLM pool names, `tags`/`level` wire fields or numeric sleep policy.
The vLLM adapter validates its original level/tag RPC before any memory change.
Partial recovery and complete sleep/wake remain checked while scheduling is paused.

The readiness check is installed before native GPUModelRunner execution,
including CUDA graph replay; checking only Python stage forward is insufficient.
Stable in-place updates preserve graph addresses. Arbitrary pointer/layout
replacement is refused rather than clearing unrelated graphs globally.


<a id="synchronization-evidence-boundary"></a>

### Evidence boundary

CPU checks cover source/constant negative controls, real canonical storage and
receiver RPC lifecycle, physical response coverage/failure ordering, and Gloo
collectives with a native-free DDP/optimizer fixture. They do not prove native
Megatron scheduling, NCCL, CUDA kernels, allocator sleep/wake, or graph replay.
Historical V1 topology receipts do not qualify a new V2 dataflow.

The Qwen3.5-0.8B text-only/MTP-off package and SkyRL configuration completed
native V1/V2 PP1 and PP2 runs on Modal, each with W0 comparison, one real
optimizer update and W1 comparison; no W2 was produced. See the
[qualification snapshot](#skyrl-native-qualification-snapshot)
for independent artifact verification and remaining W1 bitwise differences.
PP4 and larger-model native qualification are deferred.

Primary sources: [ownership](ownership.py), [checks](checks.py),
[identity](identity.py), [transactions](sync_state.py),
[optimizer binding contract](../../sync/optimizer_binding.py),
[native optimizer binding](../../runtimes/megatron/native_optimizer.py),
[canonical transfer](../../sync/v2.py), [receiver](../../sync/v2_receiver.py),
[transfer plan](../../sync/transfer_plan.py),
[participant manifest](../../sync/participants.py), [SkyRL adapter](../../integrations/skyrl/fleet.py),
[native residency](../../runtimes/vllm/residency_v028.py),
and [vLLM 0.28.0 EngineCore](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/engine/core.py).


<a id="phase-7-skyrl-and-model-package-integration"></a>

## Phase 7: SkyRL and model-package integration


<a id="skyrl-native-qualification-snapshot"></a>

### Native qualification snapshot

On 2026-10-04, Qwen/Qwen3.5-0.8B at revision
`2fc06364715b967f1860aea9cf38778875588b17` completed four real SkyRL runs:
V1 and V2 at PP1 (4 H100s), and V1 and V2 at PP2 (8 H100s). Each used
Megatron TP2, dense DP2 and SP; two independent vLLM engines each used TP2,
the matching PP degree, native DP1 and no SP. Trainer/inference were colocated.
CP, EP, ETP, PCP and DCP were 1. Execution was text-only, BF16, MTP/speculative
decoding off, LoRA rank 0 and unquantized. Each run completed W0 comparison,
exactly one native optimizer update, W1 sync/readback/ACK and W1 comparison.
Negative controls, nonzero outputs, complete vocabulary coverage, native
lifecycle evidence and independent downloaded artifact verification passed.

For both topologies, V1/V2 W0 weights and all 362 finalized gradient tensors
were bitwise equal. W0/W1 full logits and FP32 full logprobs were exact across
128 valid response rows per topology, each covering all 248320 vocabulary
entries; trajectories and training batches also matched. W1 weights retained
9 BF16 element differences at PP1 and 6 at PP2, each one BF16 ULP. The original
full-weight bitwise gate remains false. Native grad norms differed by one FP32
ULP, placing the remaining investigation at native norm/clipping/update; the
specific reduction-order cause was not independently replayed. No kernel or
topology change was made to conceal these differences.

The qualified immutable source bundle is
`89f34aedebe8fa04d97d2d468f8e5922595077dcdd5963e7dd64e5fa5c95958f`.
Complete source, resolved configs, weights, gradients, logits, full logprobs and
receipts remain local under Git-excluded `test_examples/model_v2/parity8/` and
in Modal Volume `isoexec-model-v2-pp-proof`. GPU claims apply only to the
recorded source/runtime/H100 topologies. PP4, larger models and MTP-on remain
unverified; CPU partition coverage does not expand this native qualification.


<a id="skyrl-source-configuration"></a>

### Source configuration

`ModelSource` identifies an importable three-file author package. The workers
import `config.py` to parse raw model configuration, construct `Model(config)`
from `model.py` on meta, and use `weight.py` to map Hugging Face or local
safetensors weights. A source descriptor contains no executable object or model
instance and does not deploy the package; install it in every worker environment.

Select V2 explicitly in SkyRL:

```yaml
trainer:
  enable_isoexec: true
  ckpt_interval: -1
  hf_save_interval: -1
  resume_mode: none
  isoexec_model:
    source:
      api_version: 2
      package: isoexec.models.v2.qwen3_5_0_8b
    revision: null  # Optional Hub commit, tag or branch; resolved once in the driver.
    raw_config: {}  # Optional patch interpreted by config.py; shallow replacement without a hook.
    trainer_placement:
      leaves: 8
      leaf_dtype: bf16
    inference_placement:
      leaves: 8
      leaf_dtype: bf16
  policy:
    model:
      path: Qwen/Qwen3.5-0.8B
```

The explicit built-in dense sources are
`isoexec.models.v2.qwen3_5_0_8b` and `isoexec.models.v2.qwen3_5_9b`.
Both expose the same three-file contract. Each package defines its own `Model`
and `Block`; configuration parsing and checkpoint mapping are shared under
`isoexec.models.common`. Configuration supplies the geometry and embedding/head
ownership. The
[released 9B configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) has
32 decoder layers and an untied `lm_head.weight`, while 0.8B ties its head to the
embedding. Both source profiles execute text only with MTP disabled. Package CPU
tests check construction, capture, PP2 partitioning and weight packing; native
GPU qualification remains a separate check.

`isoexec.models.v2.qwen1_5_moe_a2_7b` provides the Qwen1.5-MoE decoder through
the same three-file contract, with its own `Model` and `Block`. Its authored
forward returns logits and per-layer `router.scores_full` outputs for the existing
auxiliary-loss integration. All three packages omit `seq` from authored forwards;
capture supplies it to registered components and generated stages retain it as
an explicit runtime input.

For a Hub ID, the driver resolves the requested revision to one commit SHA and
downloads config, safetensors, tokenizer assets and Python code into that
immutable snapshot. It rewrites the policy and enabled reference paths before
the experiment constructs its tokenizer or workers. Repeated resolution uses
the already selected local path. Workers do not independently resolve a moving
Hub branch. Parsing belongs to the selected package;
V2 source selection does not consult V1 model-family routing. The weight loader
reads the same local artifact. Local safetensors files retain their exact weight
file identity and use config/tokenizer files from their containing directory;
the native engine receives that directory for configuration and the exact file
as its checkpoint source.

Mount the snapshot cache at the same absolute path on every node, or stage the
local artifact there before worker startup. An unavailable path is an actionable
error; it never falls back to downloading moving `main` in a worker. Fully
qualified external `auto_map` code references require a separately pinned local
artifact and are refused by this Hub snapshot adapter.


<a id="skyrl-model-owned-configuration-overrides"></a>

### Model-owned configuration overrides

The optional `config.py::apply_overrides(base, patch)` hook owns the meaning of
`trainer.isoexec_model.raw_config`. It returns the effective raw JSON mapping;
`build_config(raw)` remains unchanged and receives that effective configuration.
The author still provides only `config.py`, `model.py`, and `weight.py`.

For example, a package can explicitly merge its own `text_config` fields:

```python
def apply_overrides(base, patch):
    base["text_config"].update(patch.pop("text_config", {}))
    base.update(patch)
    return base
```

The hook receives private copies, so this example cannot mutate the checkpoint
document or the caller's patch. Inputs and results must use ordinary finite JSON
values, with string keys at every mapping level. Custom objects, non-string keys,
NaN, and infinity are refused. Hooks must be deterministic and must not construct
runtime resources or depend on worker-local state.

With no hook, the existing shallow replacement behavior is retained: a patch
such as `{"text_config": {"mtp_num_hidden_layers": 0}}` replaces the entire
`text_config` subtree. The integration does not guess a deep-merge policy.

The driver resolves each configuration directory once per source/patch/checkpoint
request and base configuration contents. It rereads the small base JSON during
driver preparation and compares its ordered digest before reusing a hook result;
editing a local `config.json` at the same path therefore creates a new request.
Repeated driver queries reuse one private resolved record inside the
existing `isoexec_model` JSON mapping. Checkpoints sharing a configuration
directory, including policy/reference roles, share that resolution. The record
is published only after every artifact and hook succeeds. Do not write the
internal `_resolved_source_config` field yourself.

Workers read private copies of this effective JSON and do not rerun the hook or
read a replacement config from the checkpoint. Megatron construction, vLLM's
`raw_model_config`, its pre-instance cache, and `DefinitionIdentity` consume the
same values. A changed source, patch, or checkpoint path makes an old record
stale and raises an actionable error. Re-run driver preparation before starting
workers for the new request; this is not live model reconfiguration.


<a id="skyrl-trainer-capture-and-persistence"></a>

### Trainer capture and persistence

V2 canonical weight synchronization supports rollout updates. Native training
checkpoint save/restore and HF-format export remain unsupported: arbitrary
authored weight transformations do not supply an inverse/export contract.
SkyRL rejects positive `trainer.ckpt_interval` / `trainer.hf_save_interval`,
checkpoint resume requests and `resume_path` during driver resolution, before
workers start. Disable them as shown above; this policy does not change V1.

For standard batched rollouts, the adapter derives the trainer capture token
bound from `trainer.max_prompt_length`, `generator.sampling_params.max_generate_length`,
both train and prescore microbatch sizes, the native soft token-packing budget
and TP/CP alignment. It passes the resolved bound to capture instead of using
the local API's default of 4096. An over-budget single sequence is not truncated.

Custom/unbatched trajectories need an explicit positive packed bound:
`trainer.isoexec_capture_max_tokens: 12000`. This bounds *padded tokens in one
train/prescore microbatch*, rather than a single request or the whole rollout.
It must be at least 4 for capture. The resolved value is deployment metadata in
`IsoExecConfig.trainer_capture_max_tokens`; it does not change the three author
files. Runtime input guards still reject larger actual tensors and ask the caller
to rebuild the capture with a sufficient bound.

Megatron's default PP assignment requires the decoder-layer count to be divisible
by PP. The adapter reports that policy before native assignment; unequal first/
last stages and custom native layouts are not exposed by this V2 adapter.

Both placement policies are optional. Their defaults are `leaves: 8` and
`leaf_dtype: bf16`; they accept only those two fields. `leaves` must be a positive
integer and `leaf_dtype` is `bf16` or `fp32`. Native parallelism remains configured
independently through SkyRL's Megatron and inference-engine fields, including
their TP, PP, DP, EP and SP settings. These policies do not override native ranks,
groups or GPU allocation. Unsupported dataflow/layout/native combinations return
an admission error rather than silently reducing a degree.

Trainer/eager construction uses `build()` and vLLM construction uses `register()`.
SkyRL passes only the source descriptor and raw configuration to engine workers.
With no `trainer.isoexec_model`, the existing V1 `EngineSurface` route remains
selected. Existing SGLang, FSDP and other runtime paths are preserved; this V2
integration targets Megatron training and vLLM inference.


<a id="skyrl-training-and-prescore-evaluation"></a>

### Training and prescore evaluation

Before placement, V2 captures the same meta author model in both `.train()` and
`.eval()` modes using `torch.export`. Both semantic programs contribute to its
source identity. The programs must retain the same ordered logical layers,
component calls, state contract, tensor inventory and native PP boundary layouts.
Changing ordinary authored arithmetic between modes is supported. Changing the
component/state/storage structure between modes produces a `ShardError` naming
the required compatible contract.

The trainer compiles both programs over one placed storage owner. `.eval()` and
`.train()` select the captured program; they preserve Parameter objects, native
DDP/optimizer ownership, source identity, weight version and storage generation.
Target program references and OP bindings are checked before the mode changes.
Capture/input guards remain active. The adapter never captures a live placed
model or uses a mode switch to accept stale storage.

SkyRL prescore calls its existing model wrapper's `.eval()`. This read-only path
requires readable model weights and an installed native binding, but allows
native gradients and optimizer state to remain offloaded after a model-only
onload. Training execution still requires those resources to be restored.
Weight update and residency transactions retain their existing execution fences.


<a id="skyrl-native-weight-sessions-and-committed-versions"></a>

### Native weight sessions and committed versions

The extractor declares whether its stream is checkpoint-format. The default
framework extractor requests native checkpoint loading; IsoExec's canonical
extractor requests raw in-place loading. The declaration travels through the
existing IPC/NCCL sender to the receiver.

For vLLM 0.28, the V2 raw-session adapter delegates the actual native Worker's
start/finish bookkeeping and reuses the existing native transfer engine. Its
explicit raw-engine facade follows the native in-place lifecycle contract;
checkpoint layerwise reload is not invoked because it replaces parameter
storage. Native target reset, IPC importer lifetime and model-runner finalization
remain part of the native session. Unsupported checkpoint-format, draft, RDT,
quantized and LoRA sessions are refused before mutation.

After every physical worker finishes, its post-wake RPC revalidates local
storage, records the applied digest/version and returns READY. The vLLM 0.28
EngineCore wrapper requires all native worker replies to identify the same
source version, calls `set_weight_version()`, and validates
`get_weight_version()` in that same RPC. SkyRL waits for every server response
before resume. A local or native version publication failure prevents success.
The framework's prefix-cache salt counter is auxiliary; it does not produce or
replace the committed source version.

vLLM executes its evaluation program while attesting the same pair of semantic
profiles as the trainer. Ambient grad/inference-dependent author branches are
not additional public profiles; native numerical qualification remains required
for the admitted authored model and execution environment.

See [logical layer mapping and actionable PP errors](../../../docs/nn-component-api.md#pipeline-layer-mapping)
for automatic inference and the optional `pipeline_layers()` method. Launchers
and GPU receipts belong in Git-excluded local folders.


<a id="phase-8-native-qualification-and-limits"></a>

## Phase 8: native qualification and limits

The completed snapshot is documented under [native qualification](#skyrl-native-qualification-snapshot).
It covers Qwen3.5-0.8B V1/V2 at PP1 and PP2 on H100, each with W0 comparison,
exactly one real optimizer update, W1 sync/readback/ACK and W1 comparison.
Resolved configurations, full-vocabulary nonzero outputs, negative controls,
native engagement and independent artifact verification remain required.
W0 and all 362 finalized gradients, W0/W1 logits and full logprobs matched across
APIs; W1 retained 9/6 one-ULP BF16 element differences. The full-weight bitwise
gate remains false, and the specific native norm/reduction-order cause is not
independently replayed. PP4, larger models and MTP-on remain unverified.


<a id="architecture-decisions-and-phase-history"></a>

## Architecture decisions and phase history

> Latest status (2026-10-04): use **`torch.export` plus PyTorch functionalization** because activation `+=` must preserve later alias/view reads. FX GraphModules remain executable artifacts. Qwen3.5-0.8B V1/V2 native qualification and independent artifact verification completed for PP1 and PP2 on H100. Cross-API W0, finalized gradients, logits and full logprobs are exact; W1 has 9/6 BF16 element differences, so the full-weight bitwise gate remains false. PP4 and larger-model GPU qualification are deferred. See the [qualification scope](#skyrl-native-qualification-snapshot), [capture](#phase-2-export-capture), [native adapters](#phase-5-native-runtime-adapters), and [synchronization](#phase-6-ownership-and-synchronization).

The following frontier-model survey is retained as historical background from the earlier design discussion; it was not revalidated by this capture-decision update. Its representatives were:

- **Qwen3.8-2.4T-A95B**
- **GLM-5.3 / GLM-5.3-Flash**
- **DeepSeek-V4.1-Flash**
- **Kimi K3**

Below is a concise version you can paste into the design doc.

---


<a id="architecture-goal"></a>

### Goal

Unified Model V2 needs to transform an author-defined `nn.Module.forward()` into per-stage executable modules while continuing to reuse Megatron and vLLM for layer assignment and pipeline scheduling.

The problem has two separate steps:

```text
nn.Module.forward()
        ↓
torch.export capture + PyTorch functionalization
        ↓
Execution graph
        ↓
Partition / split
        ↓
Stage modules
        ↓
Megatron / vLLM native PP scheduler
```

Graph capture determines **what the authored forward actually executes**. Partitioning determines **where that execution graph is cut into pipeline stages**.


<a id="architecture-accepted-author-contract-2026-10-01"></a>

### Accepted author contract (2026-10-01)

The selected V2 route is `torch.export` capture plus PyTorch functionalization, an IsoExec-owned execution graph and partitioner, and executable per-stage `GraphModule`s consumed by the Megatron/vLLM adapters. This decision supersedes the earlier custom symbolic-FX tracer. Native runtimes continue to own layer assignment, PP scheduling, and communication. The former symbolic-FX receipts remain historical. The replacement export path now has separate CPU forward/gradient/input-guard evidence; this does not establish native PP support.

The user chose export because authored activation `+=` must work. Default symbolic FX can record an out-of-place addition and lose the mutation observed through subsequent alias/view reads. PyTorch functionalization must carry those effects into normalized dataflow; handwritten mutation rewrites and model-family exceptions are not the selected solution. Forward and gradient checks remain required before admission.

V1 keeps its existing `EngineSurface` and execution path. V2 uses its own dataflow adapter while retaining the existing components, OpTable, and runtime services. The model package remains three author files: `config.py`, `model.py`, and `weight.py`. The briefly proposed fourth file, `pipeline_parellism.py`, is superseded by the optional method below.


<a id="architecture-automatic-inference-with-an-annotation-only-when-needed"></a>

#### Automatic inference, with an annotation only when needed

For author-facing examples and actionable partition-failure diagnostics, see [pipeline_layers() usage and errors](../../../docs/nn-component-api.md#pipeline-layer-mapping).

First attempt to identify one unambiguous ordered sequence of logical decoder layers from module structure and the actual captured dataflow. A `ModuleList` is a candidate, not proof of execution order or layer membership. Never infer layer semantics from model-family names or attribute names such as `layers` or `blocks` alone.

When inference is ambiguous, request this optional method on the authored model:

```python
def pipeline_layers(self):
    return self.blocks
```

An explicit list or tuple of existing module references is also valid:

```python
def pipeline_layers(self):
    return [self.foo, self.bar, self.baz]
```

`pipeline_layers()` optionally provides the ordered `nn.Module` instances corresponding to the logical decoder layers used by the native runtime's PP layer assignment. It is a logical-layer mapping, not a stage definition. Models with an unambiguous inferred mapping need no annotation. If the method is present, validate and use that explicit mapping.

For the first version, each logical layer must have one enclosing `nn.Module`. Group entries such as `(self.attn0, self.mlp0)` are deferred; an author can instead place that computation in a `Block` module. Return the existing modules registered under the model, not newly constructed modules or strings.

The author does not specify PP size, rank ownership, stage numbers, embedding/head ownership, stage inputs/outputs, or FX node ranges in this method. IsoExec derives executable stages and live values across each boundary from the graph and the native runtime's assignment, and rejects a requested partition it cannot implement correctly. Inter-layer operations such as `x * 0.5` remain part of the actual graph and must not be dropped.

Required validation:

- Resolve references to the current model tree and preserve their correspondence to the captured invocation scopes. The declared layer order must agree with the actual dataflow.
- Reject unregistered references, ambiguous module aliases, overlapping layer scopes, and mappings that cannot be reconciled with the graph. A declaration does not bypass dependency, state, layout, or backend-capability checks.
- Preserve the existing requirement of one invocation of each executed stateful module per root `forward()`. Keep the terminal `LMHead` as the authored logits output.
- Derive stage I/O from live graph values, including multiple activation tensors where required. Persistent runtime cache ownership remains a separate state contract; a layer declaration does not implicitly authorize cache sharing or migration.
- Keep an internal reference-to-FQN mapping. FQNs are stable within a captured model identity; renaming a module changes its FQN and may require corresponding weight-mapping changes. Module references avoid a second author-maintained list of string paths, not all rename consequences.

When no unique mapping can be inferred and no annotation is supplied, report:

```text
Cannot uniquely infer PP logical layers.
Provide Model.pipeline_layers() returning the ordered existing nn.Module instances.
```

These are the implemented logical-layer author requirements. The scoped native qualification target is Qwen3.5-0.8B, text-only and MTP-off, at Modal PP=1 and PP=2. PP4 and larger-model GPU qualification are deferred. The broader model survey below is background, not additional model-support acceptance for this PR.

Primary API references: [Export module-call metadata and graph signatures](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export/api_reference.html), [PyTorch module traversal and aliases](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html#torch.nn.Module.named_modules).


<a id="architecture-modal-acceptance-matrix"></a>

#### Modal acceptance matrix

The latest user-selected scope is PP=1 and PP=2 for Qwen3.5-0.8B, each run through V1 and V2, with text-only execution and MTP disabled. These four native runs completed. Each topology sets the same PP degree on the Megatron trainer and each vLLM inference engine.

The combined topology retains the user's previously selected trainer TP2 + SP + dense DP2 and two independent inference engines, each with TP2. It adds the requested PP degree without reducing these axes to fit fewer GPUs:

| Case | Megatron trainer | vLLM inference | Shared physical H100s |
|---|---|---|---:|
| PP1 | TP2, SP enabled, dense DP2, PP1 | 2 engines, each TP2 and PP1 | 4 |
| PP2 | TP2, SP enabled, dense DP2, PP2 | 2 engines, each TP2 and PP2 | 8 |

Trainer and inference use the same physical GPU set through the native colocation/sleep/wake lifecycle. Each engine's internal DP degree remains 1; inference DP here is the two independent engines, with inference SP disabled. CP, EP, ETP, PCP and DCP are explicitly 1. Both topologies ran on one node; no multi-node or PP4 qualification is claimed.

This table specifies the selected combined acceptance topology. It does not claim that every parallelism axis is active: trainer CP, inference DCP/PCP and inference SP retain the earlier baseline values for these cases, and dense Qwen0.8B has no MoE experts to distribute. These case values must not become global V2 admission limits. Other placements must be checked against component semantics, native runtime capabilities, and numerical invariants; unsupported combinations require a precise diagnostic rather than silent fallback.

The user clarified that **two steps means two full-distribution comparisons, W0 and W1, with exactly one optimizer update between them**:

```text
W0 weight sync → every inference worker acknowledges → W0 full-logprob comparison
    → exactly one native optimizer update
    → W1 weight sync → every inference worker acknowledges → W1 full-logprob comparison
    → stop; no W2
```

Acceptance must establish real participation by every PP stage and both inference engines, finite gradients, changed and synchronized weights, complete selected-row/full-vocabulary FP32 bit equality at both versions, and correct native cache reset/sleep/wake/reapply behavior. Keep the pre-optimizer negative control within these qualification cases; it must perform no optimizer update. Preserve source/checkpoint/runtime identities, terminal status, and verification evidence. Do not add a separate PP1 qualification case or an unused W2 update.

Use the user's existing Modal-enforced limits. Do not introduce another budget-approval gate or alter those limits. Existing execution timeouts and failure cleanup still apply. Model launchers, recipes, and receipts remain in Git-excluded local folders; none are added to the PR. The earlier four-H100 PP1 recipe is retained as a superseded reference, not a third acceptance case.

---


<a id="architecture-candidate-approaches"></a>

### Candidate approaches

| Approach | Pros | Cons | Current view |
|---|---|---|---|
| **1. Structured model interface** | Deterministic, easy to validate, no tracing dependency | Restricts model-author freedom; requires explicit block/stage structure | Safest fallback |
| **2. `torch.distributed.pipelining`** | Official PyTorch frontend already captures forward dataflow and reconstructs stage modules | API is still alpha; automatic splitting requires full-graph `torch.export`; its runtime abstraction is not the Megatron/vLLM runtime we want to keep | Worth prototyping |
| **3. `torch.export` + functionalization + IsoExec partitioner** | PyTorch handles activation mutation/view normalization and records capture constraints | Needs an export-compatible component boundary, input/shape contracts, FQN/state mapping, and training verification | **Selected V2 route for this PR**; scoped Qwen3.5-0.8B PP1/PP2 native runs completed; see the qualified scope and remaining W1 bitwise difference |
| **4. `torch.fx.symbolic_trace` + IsoExec partitioner** | Simple, inspectable graph; useful existing prototype | Preserving general in-place/alias behavior requires additional analysis; syntax-only rewriting is insufficient | Historical prototype; superseded as the capture frontend |
| **5. `make_fx` / lower-level Dynamo capture** | Powerful tensor-level capture and useful compiler metadata | Too low-level for preserving model/module semantics cleanly | Useful internal tool, not primary design |
| **6. TorchScript (`jit.trace` / `jit.script`)** | Mature historical tooling | Poor fit with current PyTorch compiler direction and modern dynamic models | Not recommended |

PyTorch's pipeline frontend already follows the same conceptual approach: it traces the full forward graph, preserves activation flow and functional operators between modules, and reconstructs stage `nn.Module`s. Automatic splitting currently requires the model to be full-graph traceable with `torch.export`, and the pipelining package remains alpha. :chatgpt-content-reference{index="0"}

`torch.export` is stronger than bare FX for a production contract because it records the assumptions and shape constraints required for the traced program to remain valid; data-dependent Python control flow still requires explicit structured operators such as `torch.cond`. :chatgpt-content-reference{index="1"}

---


<a id="architecture-frontier-model-architecture-survey"></a>

### Frontier-model architecture survey

This is a **static architecture/code survey**, not yet an empirical test that each model successfully traces under FX/export.


<a id="architecture-qwen38"></a>

#### Qwen3.8

For the frontier representative, we use **Qwen3.8-2.4T-A95B**. It has 92 language-model layers arranged as 23 repetitions of three Gated DeltaNet layers followed by one full Gated Attention layer, with MoE throughout; the model activates 95B of 2.4T total parameters. :chatgpt-content-reference{index="2"}

```text
92 decoder blocks

3 × Gated DeltaNet + MoE
1 × Gated Attention + MoE
        × 23
```

**Natural PP boundary:** decoder-block boundaries.

**Main V2 issue:** recurrent Gated DeltaNet state must follow the correct stage, but there is no obvious requirement for arbitrary cross-layer activation edges in the normal text stack.

---


<a id="architecture-glm-53"></a>

#### GLM-5.3

The latest GLM family is **GLM-5.3**. The main GLM-5.3 model uses 78 layers and IndexShare: one full indexer is followed by several layers marked as sharing it. :chatgpt-content-reference{index="3"}

```text
Layer N:     full indexer
Layer N+1:   shared
Layer N+2:   shared
Layer N+3:   shared
```

That makes naive stage cutting more interesting: a PP boundary may separate a layer from the indexer state or object it depends on.

The same release also includes **GLM-5.3-Flash**, which uses a newly trained architecture with 45 text layers, hybrid linear attention / sparse attention, MoE, mHC, and a 24-layer vision encoder. :chatgpt-content-reference{index="4"}

```text
GLM-5.3 main:
78 text layers
DSA + IndexShare + MoE

GLM-5.3-Flash:
45 text layers
3 × linear attention
1 × sparse attention
repeated
+ mHC
+ vision tower
```

**Natural PP boundary:** decoder blocks, but the main model's IndexShare dependencies may restrict which boundaries are simple.

**Main V2 issue:** cross-layer/shared dependencies must be represented explicitly rather than assuming that every stage only receives one `hidden_states` tensor.

---


<a id="architecture-deepseek-v41-flash"></a>

#### DeepSeek-V4.1-Flash

The latest public DeepSeek model is currently **DeepSeek-V4.1-Flash**. Its official config has 40 text layers, 32 vision layers, MoE, 1M context, cross-layer KV/index source declarations, Engram memory layers, and three next-token-prediction / DSpark layers. :chatgpt-content-reference{index="5"}

Important cross-layer metadata includes:

```text
kv_source_layer_ids
index_source_layer_ids
engram_layer_ids
dspark_target_layer_ids
```

For example, the config explicitly names KV sources at layers 2, 8, 14 and 20, multiple index-source layers, and Engram modules at layers 1 and 14. :chatgpt-content-reference{index="6"}

**Natural PP boundary:** transformer-block boundaries are still the obvious starting point.

**Main V2 issue:** a block's execution can depend on information produced by another layer, so an arbitrary block boundary may require extra stage inputs or replicated/runtime-owned state.

---


<a id="architecture-kimi-k3"></a>

#### Kimi K3

The latest Kimi release is **Kimi K3**, a 2.8T native multimodal model using Kimi Delta Attention (KDA), Attention Residuals (AttnRes), and MoE. :chatgpt-content-reference{index="7"}

Its public config has:

```text
93 text layers
27 vision layers
896 experts
16 routed experts per token
hybrid KDA + full attention
AttnRes block size = 12
``` :chatgpt-content-reference{index="8"}


The important PP stress case is **Attention Residuals**. The public model implementation explicitly passes a `block_residual` tensor from one decoder layer to the next, and the root forward carries both:

```text
hidden_states
block_residual
```

through the layer loop. :chatgpt-content-reference{index="9"}

**Natural PP boundary:** decoder blocks are still valid candidates, but stage I/O may need both `hidden_states` and `block_residual`.

**Main V2 issue:** a single-tensor stage interface is insufficient.

---


<a id="architecture-compatibility-with-the-six-approaches"></a>

### Compatibility with the six approaches

Legend:

- **Good**: architecture fits the approach naturally.
- **Possible**: feasible, but IsoExec must explicitly handle additional graph/state semantics.
- **Poor**: not attractive for the V2 production design.

| Approach | Qwen3.8 | GLM-5.3 | DeepSeek-V4.1 | Kimi K3 |
|---|---|---|---|---|
| **Structured model interface** | Good | Good | Good | Good |
| **`torch.distributed.pipelining`** | Possible | Possible | Possible | Possible |
| **`torch.export` + IsoExec partitioner** | Good | Possible | Possible | Possible |
| **`torch.fx` + IsoExec partitioner** | Good for prototype | Possible | Possible | Possible |
| **`make_fx` / lower-level capture** | Possible | Possible | Possible | Possible |
| **TorchScript** | Poor | Poor | Poor | Poor |

The distinction is important: **the harder frontier architectures do not primarily break graph capture; they make stage I/O and state ownership more complicated**.

Examples:

```text
Qwen3.8
stage edge:
hidden_states

Kimi K3
stage edge:
hidden_states
+ block_residual

DeepSeek-V4.1
stage edge may additionally depend on
cross-layer KV/index state

GLM-5.3
stage ownership may include
shared indexer dependencies
```

---


<a id="architecture-approximate-stage-granularity"></a>

### Approximate stage granularity

The theoretical maximum below assumes one decoder block per stage; this is not a recommended deployment configuration.

| Model | Text layers | Natural granularity | Important restriction |
|---|---:|---|---|
| Qwen3.8-2.4T-A95B | 92 | block boundary | Gated DeltaNet state ownership |
| GLM-5.3 | 78 | block boundary | IndexShare may cross boundaries |
| GLM-5.3-Flash | 45 | block boundary | hybrid attention + mHC |
| DeepSeek-V4.1-Flash | 40 | block boundary | cross-layer KV/index/Engram dependencies |
| Kimi K3 | 93 | block boundary | AttnRes carries extra cross-layer tensor |

So V2 should not define:

```text
PP edge = one hidden_states tensor
```

Instead, the partitioner should infer a stage's actual live-out values from the captured execution graph.

---


<a id="architecture-accepted-execution-route-torchexport-plus-functionalization"></a>

### Accepted execution route: torch.export plus functionalization

For this V2 implementation we will use:

```text
Author nn.Module
      ↓
export-compatible component boundary and input/shape contract
      ↓
torch.export capture
      ↓
PyTorch functionalization
      ↓
IsoExec ExecutionGraph
      ↓
native runtime layer assignment
      ↓
IsoExec partitioner
      ↓
Executable stage GraphModules + StagePlan[]
      ↓
Megatron / vLLM adapters
```

Export is the selected capture frontend. FX remains an underlying graph/execution representation. The former symbolic-FX CPU prototype is historical evidence, not proof of the new export path. Implementation must address:

```text
How are += and later alias/view reads normalized without changing results or gradients?

How are original isoexec.nn components and OpTable calls retained across export?

How do runtime-assigned layers map to normalized graph nodes?

What values are live across a PP boundary?

How do we construct each stage forward?

How do stateful invocation sites map to ModelContract state?

How do cross-layer dependencies such as
Kimi AttnRes or GLM IndexShare cross a stage boundary?
```

The export result may still contain mutating operators. Apply PyTorch functionalization explicitly before partitioning, for example through `run_decompositions(decomp_table={})`. Preserve mutation outputs and any required input/buffer writeback. A naive `+=` to `+` rewrite can change later alias reads and is not an implementation of this contract. Functionalization alone does not prove training-gradient or distributed equivalence. [Export IRs](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export.html#inference-ir-via-run-decompositions)

Export normally inlines modules. IsoExec must provide a generic export-compatible component boundary, including the needed fake/meta behavior, and restore or retain calls to the original held components during normalization. `preserve_module_call_signature` is useful metadata, but it is not the former tracer's `is_leaf_module()` mechanism. Do not execute unbound OpTable/cache operations during capture, or replace runtime components with unrelated decomposed kernels. This work belongs in IsoExec, without extra model-author files or Qwen-specific branches. [Export API](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export/api_reference.html)

Prepare example inputs, SequenceContext structure, and dynamic-shape constraints inside the capture/integration boundary. Retain and enforce all assumptions needed for training, prefill, and decode. An authored `Block` selected by `pipeline_layers()` remains an ordinary enclosing module; map its preserved invocation metadata to the normalized graph. Native runtimes still own distributed execution and state resources.

---


<a id="architecture-backward-compatible-capture-boundary"></a>

### Backward-compatible capture boundary

The capture frontend and graph representation remain private implementation details.

The author-facing API stays:

```python
model = Model(...)

isoexec.build(
    model,
    ...
)
```

Internally, capture must prepare the authored model, representative inputs, and
shape constraints, then normalize the exported program into `ExecutionGraph`.
The exact private capture signature remains an implementation detail to verify
during Phase 2; this document does not establish a new callable API.

Selected frontend:

```text
ExportCapture + functionalization + component-call normalization
    ↓
IsoExec ExecutionGraph
```

The former symbolic-FX prototype remains a historical/reference artifact. It is not an automatic fallback when export or shape validation fails.

The partitioner should consume the IsoExec-owned representation:

```python
partition(
    graph: ExecutionGraph,
    assignment: LayerAssignment,
) -> list[StagePlan]
```

rather than consuming `torch.fx.GraphModule` directly.

This boundary allows the selected export migration to preserve the three-file author API, logical-layer annotation, and native runtime ownership. Adapter implementation may consume additional constraint/mutation metadata, but it must not become a separate model-family execution path.

---


<a id="architecture-current-direction"></a>

#### Current direction

```text
Selected route:
torch.export capture + PyTorch functionalization
    ↓
IsoExec ExecutionGraph + inferred or explicit logical-layer mapping
    ↓
native layer assignment + IsoExec partitioner
    ↓
executable stage GraphModules + StagePlan
    ↓
Megatron / vLLM adapters and native runtime
```

The acceptance target is **Qwen3.5-0.8B, text-only and MTP-off**. The current Modal scope is PP1/PP2 with the one-update W0/W1 lifecycle above. Cross-layer examples in the survey motivate a general stage-I/O representation but do not imply that their model implementations or runtime envelopes are already supported. The implemented Phase 2 preserves component/OpTable calls through an export-only fake boundary, functionalizes activation mutations, and retains runtime input guards. CPU mutation/gradient equivalence and the scoped `basedpyright` standard gate have passed; those CPU checks alone do not establish native runtime qualification.

Keep the original eight-phase plan and complete one whole phase before requesting
review. The export replacement, output-contract correction, Phase 3 local extraction,
Phase 4 storage preparation and Phase 5 native adapters are implemented for review. Work stays in the
primary `nn-module-v2-1` checkout. All Python files included in this PR must pass
`basedpyright`, including files from earlier phases.


<a id="architecture-live-primary-sources"></a>

##### Live primary sources

Qwen3.8 official repository and current model config/model card: :chatgpt-content-reference{index="10"}
DeepSeek-V4.1-Flash official Hugging Face repository/config: :chatgpt-content-reference{index="11"}
GLM-5.3 official repository/config and GLM-5.3-Flash config: :chatgpt-content-reference{index="12"}
Kimi K3 official model/config/source: :chatgpt-content-reference{index="13"}
Current PyTorch pipeline/export documentation: :chatgpt-content-reference{index="14"}


<a id="architecture-latest-decision-v2-moe-output-follows-the-hidden-state-input-dtype-2026-10-01"></a>

#### Latest decision: V2 MoE output follows the hidden-state input dtype (2026-10-01)

The user selected **the original hidden-state input dtype for the externally
visible output of V2 MoE**. This supersedes both the proposed FP32 boundary and
intermediate fixed-BF16 decision. It is an explicit output policy, not an inference
from weight storage or accumulation dtype. Existing BF16 model inputs therefore
receive BF16 outputs; wider inputs require matching native operation support.

Preserve router, routing probability and accumulation precision. Convert only the
complete routed/shared result at the final component boundary, including both
ordinary combine/scatter and `combined_local` returns. The source captures the
original input dtype before any movement. Unprepared V1 defaults/facts remain
unchanged; LMHead logits remain FP32. The MoE source includes the requested TODO
for discussion with Alex about precision boundaries and fused native paths.

**Implemented Phase 2 correction:** components provide `abstract_output()` by
running their existing forward on an isolated FakeTensor copy with OP-owned
abstract bindings. Pure PyTorch operations reuse existing definitions; opaque
value-dependent cores provide explicit metadata rules. The exporter has no
component-type dtype table. It carries inferred strides/device as well as shape
and dtype, and normalization retains runtime metadata checks and original OpTable
ownership. Logical output policy is selected before capture/real placement.

The focused current selection passed 180 CPU tests with one CUDA-only skip, and
all 29 PR Python files passed basedpyright standard with zero errors/warnings.
MoE BF16 and FP32 reference cases match an explicit final-cast oracle in forward,
input gradients and parameter gradients; early-BF16 rounding is a negative
control. Existing V1 parity and the dynamic-token probe also passed. These checks
do not qualify native GPU precision or distributed behavior. An implementation
that already rounded to BF16 cannot satisfy a wider numerical contract by merely
upcasting; later native admission must check this.

At this Phase 2 receipt, local extraction/native adapters were later work.
The current Phase 5 status is recorded below; the original eight phases and
The current native qualification scope is the PP1/PP2 matrix above; PP4 is deferred.


<a id="architecture-standard-text-model-root-input-dtype-accepted-2026-10-01"></a>

##### Standard text-model root input dtype (accepted 2026-10-01)

The standard text-only model entrypoint uses **`torch.int64` for root
`input_ids`**. The text-model adapter owns this shared input specification: its
capture-example builder and real runtime input preparation must use the same
dtype. Megatron and vLLM adapters may normalize integer token IDs to int64 before
entering the authored model; floating-point token IDs must be rejected rather
than silently converted. This is not inferred from model weights or model-family
names.

This rule applies only to token IDs at the standard text-model root. Hidden
states, `inputs_embeds`, sequence offsets and other inputs retain their own
contracts. Generic V2 capture still accepts explicitly provided input metadata;
it must not force every argument or every model to int64. Ordinary text-model
authors keep the three-file interface.

The Phase 5 text-input provider and native adapter normalization are now
implemented. Dynamic shapes, devices, positions and sequence metadata retain
their guards; int32/int64 normalization applies only to standard token IDs.
The [native input contract](#phase-5-native-runtime-adapters) describes this path.


<a id="architecture-phase-3-implementation-status"></a>

##### Phase 3 implementation status

See the [stage extraction API](#phase-3-stage-partitioning). The local
partitioner now consumes native assignments, preserves live values and canonical
ownership, and exposes separate terminal body/head programs. CPU PP2/PP4
test-only composition and gradient checks passed. This is not a native runtime
or P2P qualification. Placement and loading are now implemented in Phase 4
below; native adapter implementation is recorded under Phase 5 below.


<a id="architecture-phase-4-implementation-status"></a>

##### Phase 4 implementation status

See [storage preparation](#phase-4-storage-and-placement) for the implemented
`weight.py::weight_map(model)` contract and full lifecycle. Global tensor facts
come from component ownership, without V1 path assumptions. Each selected stage
is cloned, placed once, locally allocated and loaded from HF/local safetensors.
Canonical identities, parameter ties and synchronized buffers are retained.
State/cache queries reuse ModelContract; declared slots and actual OP bindings
remain separate records. Native distributed stage execution stays blocked until
Phase 5 supplies validated local layouts and resources. Existing component
placement admission is preserved; no singleton-only V2 policy is introduced.


<a id="architecture-phase-4-correction"></a>

##### Phase 4 correction

The V2 load path now refreshes only packing owned by the selected stage and does
not advance the process-wide packing sync epoch. Components/holders supply
neutral planning metadata; V2 consumes supported shared storage primitives.
Worker-local storage snapshots revoke stale assumptions before a load, remain
invalid after failure and detect direct storage/binding replacements. They are
candidate storage evidence, not native execution admission. See the
[updated preparation contract](#phase-4-storage-and-placement) and
[correction review](../../../test_examples/model_v2/review/phase_04_fix.md).


<a id="architecture-phase-5-implementation-status"></a>

##### Phase 5 implementation status

The independent V2 runtime now executes the generated stage dataflow through
Megatron and vLLM adapter ABIs, preserving original components and OpTable.
It lowers supported TP/SP layouts, keeps pure scalar metadata worker-local,
and validates storage/configuration/mode/OP bindings before execution. See
[the complete runtime contract](#phase-5-native-runtime-adapters) for public
construction, input profiles, stage schemas, head handling and actionable errors.

Megatron's native variable-shape wire carries a differentiable feature envelope
for same-token/same-dtype tensors. vLLM uses named token-major IntermediateTensors
and canonical token roots; the final runner selects rows before the original
LMHead executes. State/cache ownership comes from declared component facts and
StateRefs rather than model paths or a reconstructed V1 EngineSurface.

A generic packed-root capability is read by two SkyRL preprocessing call sites.
Source/YAML configuration remains Phase 7; the original eight phases and two
Modal cases are unchanged. Cross-PP tied gradients, canonical synchronization,
peer/version gates and native CUDA graph retirement remain Phase 6. Python
revalidation alone cannot authorize replay of a graph holding old storage.
CPU adapter checks do not establish native GPU/collective execution.


<a id="architecture-phase-5-architecture-cleanup"></a>

##### Phase 5 architecture cleanup

The partitioner now consumes neutral `dataflow.py` provenance without importing
runtime code. Closed component token contracts and exact/shared semantic rules
feed read-only `analysis.py`, producing frozen LoweringPlan records. The separate
`lowering.py` mechanically executes planned actions; RuntimeStage retains
admission, binding and lifecycle. Existing numerical OpTable and Seams remain
the owners of operations and communication.

Megatron uses the neutral storage lifecycle API and performs final initial
admission after host setup. DDP/optimizer updates still revalidate storage.
vLLM pre-instance classification/state queries share a bounded process-local
immutable facts cache, while rank-local projection and CUDA execution capture
remain outside it. Cache identity describes source/configuration/capture inputs,
not deployment ranks/groups or a verified code fingerprint. See the updated
[runtime contract](#phase-5-native-runtime-adapters).

This completes the five requested cleanup items within Phase 5. Phase 6/7/8
ownership, the three author files and the two selected Modal cases are unchanged.


<a id="architecture-phase-5-correctness-correction"></a>

##### Phase 5 correctness correction

StagePlan now carries generic cross-stage canonical parameter consumer facts.
The graph remains representable, while Megatron refuses unsupported cross-stage
training before execution, including frozen parameters. Static eval anchors its
prepared owner's initial generation; local mutation/reload cannot be re-admitted
through a new runtime view. This is local protection, not distributed version
agreement. Cross-PP gradient/replica synchronization remains Phase 6.

V2 public name emission uses WeightEmissionHost, actual held bindings and existing
declared tie-owner semantics; it does not invent a V1 cfg or a generic PP owner.
Both SkyRL packed-root consumers share a generic helper and are covered by real
preprocessing output checks. Mathematical canonical-gradient summation is now a
separate local oracle, with untied fixtures for production adapter ABI checks.
vLLM class registration has one plugin owner, with success-only readiness flags
and explicit failure/retry coverage. See the [runtime contract](#phase-5-native-runtime-adapters).
